//! Hygienic lexical-scope flattening, `.func` DAG inlining, and symbol normalization for
//! `sm_120`/`sm_120a` PTX.
//!
//! This pass is shared by both the formal verifier (`ptx::lower`) and the silicon-calibrated
//! simulator (`sim::exec`), guaranteeing a single normalized instruction stream with unique
//! monotonic `site_id`s, zero nested scopes, zero `.func` calls, and unified `.extern .shared`
//! aliasing.

use super::ast::{
    Operand, PredGuard, PtxDataDecl, PtxEntry, PtxFunc, PtxInst, PtxModule, PtxParam, PtxRegDecl,
    PtxSmemDecl, PtxStmt,
};
use super::lower::LowerError;
use std::collections::{BTreeMap, BTreeSet};

/// Maximum number of normalized instructions permitted after flattening and `.func` inlining.
pub const MAX_NORMALIZED_INSTS: usize = 65_536;
/// Maximum static `.func` call nesting depth permitted during DAG inlining.
pub const MAX_CALL_DEPTH: usize = 16;

/// Source origin metadata for a normalized instruction `site_id`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SiteOrigin {
    pub source_line: u32,
    pub call_stack: Vec<String>,
}

/// Mapping from normalized `site_id` (`1..=N`) back to original PTX source line and call stack.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SiteOriginTable {
    pub by_site: BTreeMap<u32, SiteOrigin>,
}

impl SiteOriginTable {
    pub fn source_line(&self, site_id: u32) -> u32 {
        self.by_site
            .get(&site_id)
            .map(|o| o.source_line)
            .unwrap_or(site_id)
    }

    pub fn call_stack(&self, site_id: u32) -> &[String] {
        self.by_site
            .get(&site_id)
            .map(|o| o.call_stack.as_slice())
            .unwrap_or(&[])
    }
}

/// Normalized, flat, single-entry PTX kernel ready for CFG construction, lowering, and simulation.
#[derive(Clone, Debug)]
pub struct NormalizedEntry {
    pub entry: PtxEntry,
    pub data_decls: Vec<PtxDataDecl>,
    pub origins: SiteOriginTable,
}

#[derive(Clone, Debug)]
struct RangeRegRename {
    old_prefix: String,
    count: u32,
    new_prefix: String,
}

#[derive(Clone, Debug, Default)]
struct ScopeFrame {
    exact_regs: BTreeMap<String, String>,
    range_regs: Vec<RangeRegRename>,
    labels: BTreeMap<String, String>,
    /// Local `.param` symbol name -> `(backing_reg_name, dtype)`.
    local_params: BTreeMap<String, (String, String)>,
    /// Hoisted scoped static `.shared` symbol name -> unique hoisted name.
    shared_renames: BTreeMap<String, String>,
    /// Declared `.local` symbols in this scope (fail closed only when actually referenced/accessed).
    local_syms: BTreeSet<String>,
}

struct Normalizer<'a> {
    module: &'a PtxModule,
    funcs: BTreeMap<&'a str, &'a PtxFunc>,
    allowed_extern_funcs: &'a BTreeSet<String>,
    all_extern_names: BTreeSet<String>,
    extern_decl_order: Vec<PtxSmemDecl>,
    next_scope_id: u32,
    out_regs: Vec<PtxRegDecl>,
    out_static_shared: Vec<PtxSmemDecl>,
    out_stmts: Vec<PtxStmt>,
    out_call_stacks: Vec<Vec<String>>,
    inst_count: usize,
    call_stack: Vec<String>,
}

struct ScopeSlice<'a> {
    line: u32,
    regs: &'a [PtxRegDecl],
    shared: &'a [PtxSmemDecl],
    local_params: &'a [PtxParam],
    local_syms: &'a [String],
    stmts: &'a [PtxStmt],
}

impl<'a> Normalizer<'a> {
    fn new(
        module: &'a PtxModule,
        allowed_extern_funcs: &'a BTreeSet<String>,
    ) -> Result<Self, LowerError> {
        let mut funcs = BTreeMap::new();
        for f in &module.funcs {
            if funcs.insert(f.name.as_str(), f).is_some() {
                return Err(LowerError::contract(
                    f.line,
                    format!("duplicate `.func` definition `{}`", f.name),
                ));
            }
        }
        let mut all_extern_names = BTreeSet::new();
        let mut extern_decl_order = Vec::new();
        for sm in &module.extern_shared {
            if sm.is_extern {
                all_extern_names.insert(sm.name.clone());
                extern_decl_order.push(sm.clone());
            }
        }
        Ok(Self {
            module,
            funcs,
            allowed_extern_funcs,
            all_extern_names,
            extern_decl_order,
            next_scope_id: 0,
            out_regs: Vec::new(),
            out_static_shared: Vec::new(),
            out_stmts: Vec::new(),
            out_call_stacks: Vec::new(),
            inst_count: 0,
            call_stack: Vec::new(),
        })
    }

    fn alloc_scope_id(&mut self) -> u32 {
        let id = self.next_scope_id;
        self.next_scope_id = self.next_scope_id.saturating_add(1);
        id
    }

    fn check_volatile_warpid(op: &Operand) -> Option<&'static str> {
        match op {
            Operand::Reg(r) if r == "%warpid" => Some("%warpid"),
            Operand::Reg(r) if r == "%nwarpid" => Some("%nwarpid"),
            Operand::Mem { base, .. } if base == "%warpid" => Some("%warpid"),
            Operand::Mem { base, .. } if base == "%nwarpid" => Some("%nwarpid"),
            Operand::DualReg(a, b) => {
                if a == "%warpid" || b == "%warpid" {
                    Some("%warpid")
                } else if a == "%nwarpid" || b == "%nwarpid" {
                    Some("%nwarpid")
                } else {
                    None
                }
            }
            Operand::TensorCoord { base, coords } => {
                if base == "%warpid" {
                    Some("%warpid")
                } else if base == "%nwarpid" {
                    Some("%nwarpid")
                } else {
                    coords.iter().find_map(Self::check_volatile_warpid)
                }
            }
            Operand::Tuple(items) => items.iter().find_map(Self::check_volatile_warpid),
            _ => None,
        }
    }

    fn push_inst(&mut self, inst: PtxInst) -> Result<(), LowerError> {
        for op in &inst.operands {
            if let Some(reg) = Self::check_volatile_warpid(op) {
                return Err(LowerError::contract(
                    inst.line,
                    format!(
                        "PTX `{reg}` reads a volatile physical SM warp slot rather than the logical CTA warp index; derive CTA warp index from `%tid` (e.g. `shr.u32 %r_wid, %r_tid, 5` for 1D CTAs)"
                    ),
                ));
            }
        }
        self.inst_count += 1;
        if self.inst_count > MAX_NORMALIZED_INSTS {
            return Err(LowerError::contract(
                inst.line,
                format!(
                    "normalized instruction count exceeds limit ({MAX_NORMALIZED_INSTS}); kernel or inlined `.func` expansion is too large"
                ),
            ));
        }
        self.out_stmts.push(PtxStmt::Inst(inst));
        self.out_call_stacks.push(self.call_stack.clone());
        Ok(())
    }

    fn push_label(&mut self, line: u32, name: String) {
        self.out_stmts.push(PtxStmt::Label { line, name });
        self.out_call_stacks.push(Vec::new());
    }

    fn make_reg_name(dtype: &str, scope_id: u32, kind: &str, raw: &str) -> String {
        let tag = if dtype == "pred" { "%p" } else { "%r" };
        let clean = raw.trim_start_matches('%');
        format!("{tag}__vk_{kind}{scope_id}_{clean}")
    }

    fn register_reg_decl(&mut self, frame: &mut ScopeFrame, scope_id: u32, decl: &PtxRegDecl) {
        let needs_rename = scope_id > 0 || !decl.prefix.starts_with('%');
        if !needs_rename {
            self.out_regs.push(decl.clone());
            return;
        }
        let renamed = Self::make_reg_name(&decl.dtype, scope_id, "s", &decl.prefix);
        if let Some(count) = decl.count {
            frame.range_regs.push(RangeRegRename {
                old_prefix: decl.prefix.clone(),
                count,
                new_prefix: renamed.clone(),
            });
            self.out_regs.push(PtxRegDecl {
                dtype: decl.dtype.clone(),
                prefix: renamed,
                count: Some(count),
            });
        } else {
            frame
                .exact_regs
                .insert(decl.prefix.clone(), renamed.clone());
            self.out_regs.push(PtxRegDecl {
                dtype: decl.dtype.clone(),
                prefix: renamed,
                count: None,
            });
        }
    }

    fn register_local_param(
        &mut self,
        frame: &mut ScopeFrame,
        scope_id: u32,
        line: u32,
        param: &PtxParam,
    ) -> Result<String, LowerError> {
        if param.array_len.is_some() {
            return Err(LowerError::contract(
                line,
                format!(
                    "aggregate local `.param` array `{}` is unsupported in canonical PTX normalization",
                    param.name
                ),
            ));
        }
        let backing = Self::make_reg_name(&param.dtype, scope_id, "lp", &param.name);
        self.out_regs.push(PtxRegDecl {
            dtype: param.dtype.clone(),
            prefix: backing.clone(),
            count: None,
        });
        frame
            .local_params
            .insert(param.name.clone(), (backing.clone(), param.dtype.clone()));
        Ok(backing)
    }

    fn register_shared_decl(&mut self, frame: &mut ScopeFrame, scope_id: u32, sm: &PtxSmemDecl) {
        if sm.is_extern {
            self.all_extern_names.insert(sm.name.clone());
            self.extern_decl_order.push(sm.clone());
            return;
        }
        if scope_id == 0 {
            self.out_static_shared.push(sm.clone());
        } else {
            let hoisted = format!("__vk_smem_s{scope_id}_{}", sm.name);
            frame
                .shared_renames
                .insert(sm.name.clone(), hoisted.clone());
            let mut renamed = sm.clone();
            renamed.name = hoisted;
            self.out_static_shared.push(renamed);
        }
    }

    fn prescan_labels(frame: &mut ScopeFrame, scope_id: u32, stmts: &[PtxStmt]) {
        for st in stmts {
            if let PtxStmt::Label { name, .. } = st {
                let mapped = if scope_id == 0 {
                    name.clone()
                } else {
                    format!("$__vk_s{scope_id}_{name}")
                };
                frame.labels.insert(name.clone(), mapped);
            }
        }
    }

    fn lookup_reg(frames: &[ScopeFrame], name: &str) -> Option<String> {
        for frame in frames.iter().rev() {
            if let Some(mapped) = frame.exact_regs.get(name) {
                return Some(mapped.clone());
            }
            for rr in &frame.range_regs {
                if let Some(suffix) = name.strip_prefix(&rr.old_prefix)
                    && !suffix.is_empty()
                    && suffix.bytes().all(|b| b.is_ascii_digit())
                    && let Ok(idx) = suffix.parse::<u32>()
                    && idx < rr.count
                {
                    return Some(format!("{}{idx}", rr.new_prefix));
                }
            }
        }
        None
    }

    fn lookup_label(frames: &[ScopeFrame], name: &str) -> Option<String> {
        for frame in frames.iter().rev() {
            if let Some(mapped) = frame.labels.get(name) {
                return Some(mapped.clone());
            }
        }
        None
    }

    fn lookup_local_param(frames: &[ScopeFrame], name: &str) -> Option<(String, String)> {
        for frame in frames.iter().rev() {
            if let Some(mapped) = frame.local_params.get(name) {
                return Some(mapped.clone());
            }
        }
        None
    }

    fn lookup_shared(frames: &[ScopeFrame], name: &str) -> Option<String> {
        for frame in frames.iter().rev() {
            if let Some(mapped) = frame.shared_renames.get(name) {
                return Some(mapped.clone());
            }
        }
        None
    }

    fn rewrite_guard(frames: &[ScopeFrame], guard: &PredGuard) -> PredGuard {
        let pred_reg =
            Self::lookup_reg(frames, &guard.pred_reg).unwrap_or_else(|| guard.pred_reg.clone());
        PredGuard {
            negated: guard.negated,
            pred_reg,
        }
    }

    fn rewrite_operand(frames: &[ScopeFrame], op: &Operand) -> Operand {
        match op {
            Operand::Reg(r) => {
                Operand::Reg(Self::lookup_reg(frames, r).unwrap_or_else(|| r.clone()))
            }
            Operand::Ident(id) => {
                if let Some(r) = Self::lookup_reg(frames, id) {
                    Operand::Reg(r)
                } else if let Some(sm) = Self::lookup_shared(frames, id) {
                    Operand::Ident(sm)
                } else {
                    Operand::Ident(id.clone())
                }
            }
            Operand::Mem { base, offset } => {
                let new_base = Self::lookup_reg(frames, base)
                    .or_else(|| Self::lookup_shared(frames, base))
                    .unwrap_or_else(|| base.clone());
                Operand::Mem {
                    base: new_base,
                    offset: *offset,
                }
            }
            Operand::TensorCoord { base, coords } => {
                let new_base = Self::lookup_reg(frames, base)
                    .or_else(|| Self::lookup_shared(frames, base))
                    .unwrap_or_else(|| base.clone());
                let new_coords = coords
                    .iter()
                    .map(|c| Self::rewrite_operand(frames, c))
                    .collect();
                Operand::TensorCoord {
                    base: new_base,
                    coords: new_coords,
                }
            }
            Operand::Tuple(items) => Operand::Tuple(
                items
                    .iter()
                    .map(|item| Self::rewrite_operand(frames, item))
                    .collect(),
            ),
            Operand::DualReg(a, b) => {
                let new_a = if a == "_" {
                    a.clone()
                } else {
                    Self::lookup_reg(frames, a).unwrap_or_else(|| a.clone())
                };
                let new_b = if b == "_" {
                    b.clone()
                } else {
                    Self::lookup_reg(frames, b).unwrap_or_else(|| b.clone())
                };
                Operand::DualReg(new_a, new_b)
            }
            Operand::ImmInt(v) => Operand::ImmInt(*v),
            Operand::ImmF32Bits(b) => Operand::ImmF32Bits(*b),
            Operand::ImmF64Bits(b) => Operand::ImmF64Bits(*b),
            Operand::Discard => Operand::Discard,
        }
    }

    fn flatten_block(
        &mut self,
        frames: &mut Vec<ScopeFrame>,
        scope_id: u32,
        block: ScopeSlice<'_>,
        callee_epilogue: Option<&str>,
    ) -> Result<(), LowerError> {
        let mut frame = ScopeFrame::default();
        for r in block.regs {
            self.register_reg_decl(&mut frame, scope_id, r);
        }
        for sm in block.shared {
            self.register_shared_decl(&mut frame, scope_id, sm);
        }
        for lp in block.local_params {
            self.register_local_param(&mut frame, scope_id, block.line, lp)?;
        }
        for ls in block.local_syms {
            frame.local_syms.insert(ls.clone());
        }
        Self::prescan_labels(&mut frame, scope_id, block.stmts);
        frames.push(frame);
        let res = self.flatten_stmts(frames, block.stmts, callee_epilogue);
        frames.pop();
        res
    }

    fn flatten_stmts(
        &mut self,
        frames: &mut Vec<ScopeFrame>,
        stmts: &[PtxStmt],
        callee_epilogue: Option<&str>,
    ) -> Result<(), LowerError> {
        for st in stmts {
            match st {
                PtxStmt::Pragma { .. } => {}
                PtxStmt::Label { line, name } => {
                    let mapped = Self::lookup_label(frames, name).unwrap_or_else(|| name.clone());
                    self.push_label(*line, mapped);
                }
                PtxStmt::Scope(blk) => {
                    let inner_id = self.alloc_scope_id();
                    self.flatten_block(
                        frames,
                        inner_id,
                        ScopeSlice {
                            line: blk.line,
                            regs: &blk.regs,
                            shared: &blk.shared,
                            local_params: &blk.local_params,
                            local_syms: &blk.local_syms,
                            stmts: &blk.stmts,
                        },
                        callee_epilogue,
                    )?;
                }
                PtxStmt::Inst(inst) => {
                    self.normalize_inst(frames, inst, callee_epilogue)?;
                }
            }
        }
        Ok(())
    }

    fn normalize_inst(
        &mut self,
        frames: &[ScopeFrame],
        inst: &PtxInst,
        callee_epilogue: Option<&str>,
    ) -> Result<(), LowerError> {
        if inst.opcode == "call" {
            return self.inline_call(frames, inst);
        }

        let guard = inst.guard.as_ref().map(|g| Self::rewrite_guard(frames, g));

        if inst.opcode == "ret"
            && let Some(epilogue) = callee_epilogue
        {
            return self.push_inst(PtxInst {
                line: inst.line,
                site_id: 0,
                guard,
                opcode: "bra".to_string(),
                modifiers: Vec::new(),
                operands: vec![Operand::Ident(epilogue.to_string())],
            });
        }

        if inst.opcode == "bra" {
            let mut operands = Vec::with_capacity(inst.operands.len());
            for (idx, op) in inst.operands.iter().enumerate() {
                if idx == 0 {
                    match op {
                        Operand::Ident(lbl) | Operand::Reg(lbl) => {
                            let mapped =
                                Self::lookup_label(frames, lbl).unwrap_or_else(|| lbl.clone());
                            operands.push(Operand::Ident(mapped));
                        }
                        other => operands.push(Self::rewrite_operand(frames, other)),
                    }
                } else {
                    operands.push(Self::rewrite_operand(frames, op));
                }
            }
            return self.push_inst(PtxInst {
                line: inst.line,
                site_id: 0,
                guard,
                opcode: inst.opcode.clone(),
                modifiers: inst.modifiers.clone(),
                operands,
            });
        }

        // Lower local `.param` `st.param` / `ld.param` to typed scalar `mov`.
        if inst.opcode == "st"
            && inst.has_modifier("param")
            && inst.operands.len() == 2
            && let Operand::Mem { base, offset } = &inst.operands[0]
            && let Some((backing_reg, param_dtype)) = Self::lookup_local_param(frames, base)
        {
            if *offset != 0 {
                return Err(LowerError::contract(
                    inst.line,
                    format!(
                        "non-zero offset {offset} in `st.param` on local parameter `{base}` is unsupported"
                    ),
                ));
            }
            let val = Self::rewrite_operand(frames, &inst.operands[1]);
            let mov_ty = inst.modifiers.last().cloned().unwrap_or(param_dtype);
            return self.push_inst(PtxInst {
                line: inst.line,
                site_id: 0,
                guard,
                opcode: "mov".to_string(),
                modifiers: vec![mov_ty],
                operands: vec![Operand::Reg(backing_reg), val],
            });
        }

        if inst.opcode == "ld"
            && inst.has_modifier("param")
            && inst.operands.len() == 2
            && let Operand::Mem { base, offset } = &inst.operands[1]
            && let Some((backing_reg, param_dtype)) = Self::lookup_local_param(frames, base)
        {
            if *offset != 0 {
                return Err(LowerError::contract(
                    inst.line,
                    format!(
                        "non-zero offset {offset} in `ld.param` on local parameter `{base}` is unsupported"
                    ),
                ));
            }
            let dst = Self::rewrite_operand(frames, &inst.operands[0]);
            let mov_ty = inst.modifiers.last().cloned().unwrap_or(param_dtype);
            return self.push_inst(PtxInst {
                line: inst.line,
                site_id: 0,
                guard,
                opcode: "mov".to_string(),
                modifiers: vec![mov_ty],
                operands: vec![dst, Operand::Reg(backing_reg)],
            });
        }

        let is_local_mem_op =
            matches!(inst.opcode.as_str(), "ld" | "st" | "cvta") && inst.has_modifier("local");
        let refs_local_sym = if frames.iter().any(|f| !f.local_syms.is_empty()) {
            let mut syms = BTreeSet::new();
            for op in &inst.operands {
                collect_operand_symbols(op, &mut syms);
            }
            syms.iter()
                .any(|s| frames.iter().any(|f| f.local_syms.contains(s)))
        } else {
            false
        };
        if is_local_mem_op || refs_local_sym {
            return self.push_inst(PtxInst {
                line: inst.line,
                site_id: 0,
                guard,
                opcode: "alloca".to_string(),
                modifiers: vec!["local".to_string()],
                operands: Vec::new(),
            });
        }

        let operands = inst
            .operands
            .iter()
            .map(|op| Self::rewrite_operand(frames, op))
            .collect();
        self.push_inst(PtxInst {
            line: inst.line,
            site_id: 0,
            guard,
            opcode: inst.opcode.clone(),
            modifiers: inst.modifiers.clone(),
            operands,
        })
    }

    fn resolve_call_actual(frames: &[ScopeFrame], op: &Operand) -> Operand {
        if let Operand::Ident(name) = op
            && let Some((backing, _)) = Self::lookup_local_param(frames, name)
        {
            return Operand::Reg(backing);
        }
        Self::rewrite_operand(frames, op)
    }

    fn inline_call(
        &mut self,
        caller_frames: &[ScopeFrame],
        inst: &PtxInst,
    ) -> Result<(), LowerError> {
        let (rets, callee_op, args): (&[Operand], &Operand, &[Operand]) =
            match inst.operands.as_slice() {
                [Operand::Tuple(rets), callee, Operand::Tuple(args), ..] => (rets, callee, args),
                [Operand::Tuple(rets), callee] => (rets, callee, &[]),
                [callee, Operand::Tuple(args), ..] => (&[], callee, args),
                [callee] => (&[], callee, &[]),
                _ => {
                    return Err(LowerError::contract(
                        inst.line,
                        format!("malformed `call` operand list in `{inst}`"),
                    ));
                }
            };

        let callee_name = match callee_op {
            Operand::Ident(name) if Self::lookup_reg(caller_frames, name).is_none() => {
                name.as_str()
            }
            _ => {
                return Err(LowerError::contract(
                    inst.line,
                    format!(
                        "indirect `call` through register `{callee_op}` is forbidden in canonical PTX"
                    ),
                ));
            }
        };

        let Some(&func) = self.funcs.get(callee_name) else {
            return Err(LowerError::contract(
                inst.line,
                format!("unresolved `.func` call target `{callee_name}`"),
            ));
        };
        let Some(body) = &func.body else {
            if self.allowed_extern_funcs.contains(callee_name) {
                let guard = inst
                    .guard
                    .as_ref()
                    .map(|g| Self::rewrite_guard(caller_frames, g));
                let mut operands = Vec::new();
                if !rets.is_empty() {
                    operands.push(Operand::Tuple(
                        rets.iter()
                            .map(|r| Self::resolve_call_actual(caller_frames, r))
                            .collect(),
                    ));
                }
                operands.push(Operand::Ident(callee_name.to_string()));
                if !args.is_empty() {
                    operands.push(Operand::Tuple(
                        args.iter()
                            .map(|a| Self::resolve_call_actual(caller_frames, a))
                            .collect(),
                    ));
                }
                return self.push_inst(PtxInst {
                    line: inst.line,
                    site_id: 0,
                    guard,
                    opcode: "call".to_string(),
                    modifiers: inst.modifiers.clone(),
                    operands,
                });
            }
            return Err(LowerError::contract(
                inst.line,
                format!(
                    "external or bodyless `.func` call `{callee_name}` is forbidden in canonical PTX"
                ),
            ));
        };

        if self.call_stack.iter().any(|c| c == callee_name) {
            return Err(LowerError::contract(
                inst.line,
                format!("recursive `.func` call cycle detected involving `{callee_name}`"),
            ));
        }
        if self.call_stack.len() >= MAX_CALL_DEPTH {
            return Err(LowerError::contract(
                inst.line,
                format!(
                    "`.func` call depth exceeds maximum limit ({MAX_CALL_DEPTH}) at `{callee_name}`"
                ),
            ));
        }
        if args.len() != func.params.len() {
            return Err(LowerError::contract(
                inst.line,
                format!(
                    "`.func {callee_name}` expects {} arguments, got {}",
                    func.params.len(),
                    args.len()
                ),
            ));
        }
        if rets.len() != func.ret_params.len() {
            return Err(LowerError::contract(
                inst.line,
                format!(
                    "`.func {callee_name}` returns {} values, call site binds {}",
                    func.ret_params.len(),
                    rets.len()
                ),
            ));
        }

        let call_scope_id = self.alloc_scope_id();
        let epilogue_label = format!("$__vk_ret_{call_scope_id}");
        let skip_label = inst
            .guard
            .as_ref()
            .map(|_| format!("$__vk_call_skip_{call_scope_id}"));

        if let (Some(g), Some(skip)) = (&inst.guard, &skip_label) {
            let rewritten = Self::rewrite_guard(caller_frames, g);
            self.push_inst(PtxInst {
                line: inst.line,
                site_id: 0,
                guard: Some(PredGuard {
                    negated: !rewritten.negated,
                    pred_reg: rewritten.pred_reg,
                }),
                opcode: "bra".to_string(),
                modifiers: Vec::new(),
                operands: vec![Operand::Ident(skip.clone())],
            })?;
        }

        // Build isolated lexical frame for the callee (no access to caller registers or labels).
        let mut callee_frame = ScopeFrame::default();
        for (fp, actual) in func.params.iter().zip(args.iter()) {
            if fp.array_len.is_some() {
                return Err(LowerError::contract(
                    inst.line,
                    format!(
                        "aggregate `.func` parameter `{}` on `{callee_name}` is unsupported",
                        fp.name
                    ),
                ));
            }
            let formal_reg = Self::make_reg_name(&fp.dtype, call_scope_id, "arg", &fp.name);
            self.out_regs.push(PtxRegDecl {
                dtype: fp.dtype.clone(),
                prefix: formal_reg.clone(),
                count: None,
            });
            if fp.is_reg {
                callee_frame
                    .exact_regs
                    .insert(fp.name.clone(), formal_reg.clone());
            } else {
                callee_frame
                    .local_params
                    .insert(fp.name.clone(), (formal_reg.clone(), fp.dtype.clone()));
            }
            let src = Self::resolve_call_actual(caller_frames, actual);
            self.push_inst(PtxInst {
                line: inst.line,
                site_id: 0,
                guard: None,
                opcode: "mov".to_string(),
                modifiers: vec![fp.dtype.clone()],
                operands: vec![Operand::Reg(formal_reg), src],
            })?;
        }

        let mut ret_bindings: Vec<(String, String, Operand)> =
            Vec::with_capacity(func.ret_params.len());
        for (rp, actual_ret) in func.ret_params.iter().zip(rets.iter()) {
            if rp.array_len.is_some() {
                return Err(LowerError::contract(
                    inst.line,
                    format!(
                        "aggregate `.func` return `{}` on `{callee_name}` is unsupported",
                        rp.name
                    ),
                ));
            }
            let ret_reg = Self::make_reg_name(&rp.dtype, call_scope_id, "rv", &rp.name);
            self.out_regs.push(PtxRegDecl {
                dtype: rp.dtype.clone(),
                prefix: ret_reg.clone(),
                count: None,
            });
            if rp.is_reg {
                callee_frame
                    .exact_regs
                    .insert(rp.name.clone(), ret_reg.clone());
            } else {
                callee_frame
                    .local_params
                    .insert(rp.name.clone(), (ret_reg.clone(), rp.dtype.clone()));
            }
            let dst = Self::resolve_call_actual(caller_frames, actual_ret);
            ret_bindings.push((ret_reg, rp.dtype.clone(), dst));
        }

        for r in &body.regs {
            self.register_reg_decl(&mut callee_frame, call_scope_id, r);
        }
        for sm in &body.shared {
            self.register_shared_decl(&mut callee_frame, call_scope_id, sm);
        }
        for lp in &body.local_params {
            self.register_local_param(&mut callee_frame, call_scope_id, body.line, lp)?;
        }
        for ls in &body.local_syms {
            callee_frame.local_syms.insert(ls.clone());
        }
        Self::prescan_labels(&mut callee_frame, call_scope_id, &body.stmts);

        self.call_stack.push(callee_name.to_string());
        let mut callee_frames = vec![callee_frame];
        let body_res = self.flatten_stmts(&mut callee_frames, &body.stmts, Some(&epilogue_label));
        self.call_stack.pop();
        body_res?;

        self.push_label(inst.line, epilogue_label);
        for (ret_reg, dtype, dst) in ret_bindings {
            if matches!(dst, Operand::Discard) {
                continue;
            }
            self.push_inst(PtxInst {
                line: inst.line,
                site_id: 0,
                guard: None,
                opcode: "mov".to_string(),
                modifiers: vec![dtype],
                operands: vec![dst, Operand::Reg(ret_reg)],
            })?;
        }
        if let Some(skip) = skip_label {
            self.push_label(inst.line, skip);
        }
        Ok(())
    }

    fn finish(mut self, entry: &PtxEntry) -> Result<NormalizedEntry, LowerError> {
        let mut referenced_symbols: BTreeSet<String> = BTreeSet::new();
        for st in &self.out_stmts {
            if let PtxStmt::Inst(inst) = st {
                for op in &inst.operands {
                    collect_operand_symbols(op, &mut referenced_symbols);
                }
            }
        }

        // Unify all `.extern .shared` symbols onto a single canonical dynamic shared symbol.
        let mut out_shared = Vec::new();
        if !self.extern_decl_order.is_empty() {
            let canonical_name = self
                .extern_decl_order
                .iter()
                .find(|sm| referenced_symbols.contains(&sm.name))
                .map(|sm| sm.name.clone())
                .unwrap_or_else(|| self.extern_decl_order[0].name.clone());
            let max_align = self
                .extern_decl_order
                .iter()
                .map(|sm| sm.align)
                .max()
                .unwrap_or(128)
                .max(16);
            out_shared.push(PtxSmemDecl {
                is_extern: true,
                align: max_align,
                elem_type: "b8".to_string(),
                name: canonical_name.clone(),
                count: None,
            });
            if self.all_extern_names.len() > 1 {
                for st in &mut self.out_stmts {
                    if let PtxStmt::Inst(inst) = st {
                        for op in &mut inst.operands {
                            rewrite_extern_shared_alias(
                                op,
                                &self.all_extern_names,
                                &canonical_name,
                            );
                        }
                    }
                }
            }
        }

        // Hoist only referenced module-level static `.shared` symbols so sibling entries do not
        // inflate static shared-memory budgets.
        let mut seen_static: BTreeSet<String> = BTreeSet::new();
        for sm in &self.module.extern_shared {
            if !sm.is_extern
                && referenced_symbols.contains(&sm.name)
                && seen_static.insert(sm.name.clone())
            {
                out_shared.push(sm.clone());
            }
        }
        for sm in self.out_static_shared {
            if seen_static.insert(sm.name.clone()) {
                out_shared.push(sm);
            }
        }

        // Fail closed on ANY uninitialized module `.global`/`.const` declaration (mutable
        // module-scoped globals must be passed explicitly as `.entry` parameters), and hoist
        // initialized LUTs referenced by this entry.
        let mut data_decls = Vec::new();
        for dd in &self.module.data_decls {
            if dd.init_bytes.is_none() {
                return Err(LowerError::contract(
                    dd.line,
                    format!(
                        "uninitialized module `{}` symbol `{}` is forbidden; pass mutable buffers as `.entry` parameters",
                        match dd.space {
                            super::ast::DataSpace::Const => ".const",
                            super::ast::DataSpace::Global => ".global",
                        },
                        dd.name
                    ),
                ));
            }
            if referenced_symbols.contains(&dd.name) {
                data_decls.push(dd.clone());
            }
        }

        // Assign monotonic `site_id` (`1..=N`) to every normalized instruction while recording its
        // original source line and inlined call stack.
        let mut origins = SiteOriginTable::default();
        let mut next_site_id: u32 = 1;
        for (st, stack) in self.out_stmts.iter_mut().zip(self.out_call_stacks) {
            if let PtxStmt::Inst(inst) = st {
                inst.site_id = next_site_id;
                origins.by_site.insert(
                    next_site_id,
                    SiteOrigin {
                        source_line: inst.line,
                        call_stack: stack,
                    },
                );
                next_site_id = next_site_id.saturating_add(1);
            }
        }

        let normalized_entry = PtxEntry {
            name: entry.name.clone(),
            params: entry.params.clone(),
            maxntid: entry.maxntid,
            reqntid: entry.reqntid,
            minnctapersm: entry.minnctapersm,
            maxnreg: entry.maxnreg,
            explicit_cluster: entry.explicit_cluster,
            reqnctapercluster: entry.reqnctapercluster,
            regs: self.out_regs,
            shared: out_shared,
            local_params: Vec::new(),
            local_syms: Vec::new(),
            stmts: self.out_stmts,
        };

        Ok(NormalizedEntry {
            entry: normalized_entry,
            data_decls,
            origins,
        })
    }
}

fn collect_operand_symbols(op: &Operand, out: &mut BTreeSet<String>) {
    match op {
        Operand::Ident(s) => {
            out.insert(s.clone());
        }
        Operand::Mem { base, .. } => {
            if !base.starts_with('%') {
                out.insert(base.clone());
            }
        }
        Operand::TensorCoord { base, coords } => {
            if !base.starts_with('%') {
                out.insert(base.clone());
            }
            for c in coords {
                collect_operand_symbols(c, out);
            }
        }
        Operand::Tuple(items) => {
            for item in items {
                collect_operand_symbols(item, out);
            }
        }
        Operand::Reg(_)
        | Operand::ImmInt(_)
        | Operand::ImmF32Bits(_)
        | Operand::ImmF64Bits(_)
        | Operand::DualReg(_, _)
        | Operand::Discard => {}
    }
}

fn rewrite_extern_shared_alias(op: &mut Operand, extern_names: &BTreeSet<String>, canonical: &str) {
    match op {
        Operand::Ident(s) => {
            if extern_names.contains(s.as_str()) {
                *s = canonical.to_string();
            }
        }
        Operand::Mem { base, .. } => {
            if extern_names.contains(base.as_str()) {
                *base = canonical.to_string();
            }
        }
        Operand::TensorCoord { base, coords } => {
            if extern_names.contains(base.as_str()) {
                *base = canonical.to_string();
            }
            for c in coords {
                rewrite_extern_shared_alias(c, extern_names, canonical);
            }
        }
        Operand::Tuple(items) => {
            for item in items {
                rewrite_extern_shared_alias(item, extern_names, canonical);
            }
        }
        Operand::Reg(_)
        | Operand::ImmInt(_)
        | Operand::ImmF32Bits(_)
        | Operand::ImmF64Bits(_)
        | Operand::DualReg(_, _)
        | Operand::Discard => {}
    }
}

/// Normalizes `entry` within `module`: flattens lexical `{ ... }` scopes hygienically, inlines
/// acyclic `.func` DAG calls, merges all `.extern .shared` aliases onto one canonical symbol,
/// hoists referenced module-level static `.shared` and initialized `.const`/`.global` tables,
/// and assigns unique monotonic `site_id`s (`1..=N`).
pub fn normalize_entry(
    module: &PtxModule,
    entry: &PtxEntry,
) -> Result<NormalizedEntry, LowerError> {
    normalize_entry_with_externs(module, entry, &BTreeSet::new())
}

/// Normalizes `entry` within `module`, preserving `call` instructions to explicitly declared
/// external `.extern .func` transport symbols in `allowed_extern_funcs`.
pub fn normalize_entry_with_externs(
    module: &PtxModule,
    entry: &PtxEntry,
    allowed_extern_funcs: &BTreeSet<String>,
) -> Result<NormalizedEntry, LowerError> {
    let mut norm = Normalizer::new(module, allowed_extern_funcs)?;
    let root_scope = norm.alloc_scope_id();
    let mut frames = Vec::new();
    let entry_line = entry
        .stmts
        .first()
        .map(|s| match s {
            PtxStmt::Label { line, .. } | PtxStmt::Pragma { line, .. } => *line,
            PtxStmt::Scope(b) => b.line,
            PtxStmt::Inst(i) => i.line,
        })
        .unwrap_or(1);
    norm.flatten_block(
        &mut frames,
        root_scope,
        ScopeSlice {
            line: entry_line,
            regs: &entry.regs,
            shared: &entry.shared,
            local_params: &entry.local_params,
            local_syms: &entry.local_syms,
            stmts: &entry.stmts,
        },
        None,
    )?;
    norm.finish(entry)
}
