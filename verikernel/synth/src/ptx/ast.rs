//! Typed lossless AST for canonical Hopper (`sm_90`/`sm_90a`) and Blackwell (`sm_120`/`sm_120a`)
//! PTX and real `nvcc -O3` output.

use std::fmt;
use verikernel_spec_model::CmpOp;

/// IEEE-754 / PTX directed floating-point rounding modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FloatRoundMode {
    Rn,
    Rz,
    Rm,
    Rp,
}

/// PTX matrix operand types, including packed and block-scaled encodings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F16,
    BF16,
    F32,
    E4M3,
    E5M2,
    E2M1,
    UE4M3,
    UE8M0,
}

/// Warp-level `mma.sync.aligned` instruction families.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MmaKind {
    M16N8K16Bf16,
    M16N8K16F16,
    M16N8K32Fp8 { a_is_e5m2: bool, b_is_e5m2: bool },
    M16N8K32MxFp8,
    M16N8K64NvFp4,
}

/// Input formats for Hopper warpgroup `wgmma.mma_async`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WgmmaInputKind {
    Bf16,
    F16,
    Fp8 { a_is_e5m2: bool, b_is_e5m2: bool },
}

/// Warpgroup matrix shape and input format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WgmmaKind {
    pub n_dim: u32,
    pub input: WgmmaInputKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtomicOp {
    Add,
    Min,
    Max,
    And,
    Or,
    Xor,
    Inc,
    Dec,
}

/// Parsed `.target` architecture directive.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PtxTarget {
    Sm90,
    Sm90a,
    Sm120,
    Sm120a,
    Other(String),
}

impl fmt::Display for PtxTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sm90 => write!(f, "sm_90"),
            Self::Sm90a => write!(f, "sm_90a"),
            Self::Sm120 => write!(f, "sm_120"),
            Self::Sm120a => write!(f, "sm_120a"),
            Self::Other(s) => write!(f, "{s}"),
        }
    }
}

/// Address space of a module-level `.const` or `.global` static data declaration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DataSpace {
    Const,
    Global,
}

/// Module-level static `.const` or `.global` data/table declaration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PtxDataDecl {
    pub line: u32,
    pub space: DataSpace,
    pub align: u32,
    pub elem_type: String,
    pub name: String,
    pub count: Option<u32>,
    /// Little-endian constant initializer bytes (`None` for uninitialized declarations, which fail closed).
    pub init_bytes: Option<Vec<u8>>,
}

/// Complete parsed PTX module.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PtxModule {
    pub version: String,
    pub target: PtxTarget,
    pub address_size: u32,
    pub extern_shared: Vec<PtxSmemDecl>,
    pub data_decls: Vec<PtxDataDecl>,
    pub funcs: Vec<PtxFunc>,
    pub entries: Vec<PtxEntry>,
}

/// Static or `.extern` shared-memory symbol declaration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PtxSmemDecl {
    pub is_extern: bool,
    pub align: u32,
    pub elem_type: String,
    pub name: String,
    pub count: Option<u32>,
}

/// `.entry` parameter, `.func` parameter/return value, or local call-marshaling `.param` declaration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PtxParam {
    pub is_reg: bool,
    pub dtype: String,
    pub name: String,
    pub align: Option<u32>,
    pub array_len: Option<u32>,
    pub is_ptr: bool,
}

/// `.reg` declaration inside an entry or nested lexical scope.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PtxRegDecl {
    pub dtype: String,
    pub prefix: String,
    pub count: Option<u32>,
}

/// Guard predicate on a PTX instruction (`@%p0` or `@!%p0`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PredGuard {
    pub negated: bool,
    pub pred_reg: String,
}

/// Typed PTX operand.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Operand {
    Reg(String),
    ImmInt(i64),
    /// Raw IEEE-754 bit literal (`0f3f800000` -> `0x3f80_0000`).
    ImmF32Bits(u32),
    /// Raw IEEE-754 double bit literal (`0d...`).
    ImmF64Bits(u64),
    Ident(String),
    /// Memory operand `[base]` or `[base + offset]`.
    Mem {
        base: String,
        offset: i64,
    },
    /// TMA tensor-map coordinate operand `[tmap_base, {c0, c1, ...}]`.
    TensorCoord {
        base: String,
        coords: Vec<Operand>,
    },
    /// Brace-enclosed vector registers `{%r0, %r1, ...}`, scale selector `{0, 1}`, or call arg list.
    Tuple(Vec<Operand>),
    /// Dual-output operand `%r0|%p0` used by `elect.sync` and `shfl.sync`.
    DualReg(String, String),
    /// Bit-sink discard operand `_`.
    Discard,
}

impl Operand {
    /// Invokes `f` for every non-discard register name defined by this destination operand,
    /// including both outputs of [`Operand::DualReg`] and every element of [`Operand::Tuple`].
    pub fn for_each_defined_reg<'a>(&'a self, mut f: impl FnMut(&'a str)) {
        self.for_each_defined_reg_inner(&mut f);
    }

    fn for_each_defined_reg_inner<'a>(&'a self, f: &mut impl FnMut(&'a str)) {
        match self {
            Self::Reg(r) if r != "_" => f(r.as_str()),
            Self::DualReg(r, q) => {
                if r != "_" {
                    f(r.as_str());
                }
                if q != "_" {
                    f(q.as_str());
                }
            }
            Self::Tuple(items) => {
                for item in items {
                    item.for_each_defined_reg_inner(f);
                }
            }
            _ => {}
        }
    }
}

impl fmt::Display for Operand {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Reg(r) | Self::Ident(r) => write!(f, "{r}"),
            Self::ImmInt(v) => write!(f, "{v}"),
            Self::ImmF32Bits(bits) => write!(f, "0f{bits:08x}"),
            Self::ImmF64Bits(bits) => write!(f, "0d{bits:016x}"),
            Self::Mem { base, offset } => {
                if *offset == 0 {
                    write!(f, "[{base}]")
                } else if *offset > 0 {
                    write!(f, "[{base} + {offset}]")
                } else {
                    write!(f, "[{base} - {}]", offset.unsigned_abs())
                }
            }
            Self::TensorCoord { base, coords } => {
                write!(f, "[{base}, {{")?;
                for (i, c) in coords.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{c}")?;
                }
                write!(f, "}}]")
            }
            Self::Tuple(items) => {
                write!(f, "{{")?;
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{item}")?;
                }
                write!(f, "}}")
            }
            Self::DualReg(a, b) => write!(f, "{a}|{b}"),
            Self::Discard => write!(f, "_"),
        }
    }
}

/// Single parsed PTX instruction with 1-based source line number and unique normalized `site_id`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PtxInst {
    pub line: u32,
    pub site_id: u32,
    pub guard: Option<PredGuard>,
    pub opcode: String,
    pub modifiers: Vec<String>,
    pub operands: Vec<Operand>,
}

impl PtxInst {
    pub fn full_mnemonic(&self) -> String {
        if self.modifiers.is_empty() {
            self.opcode.clone()
        } else {
            format!("{}.{}", self.opcode, self.modifiers.join("."))
        }
    }

    pub fn has_modifier(&self, m: &str) -> bool {
        self.modifiers.iter().any(|x| x == m)
    }

    /// Parses the comparison predicate modifier of a `setp` instruction, including unsigned
    /// aliases (`lo`/`ls`/`hi`/`hs`) and unordered float suffixes (`equ`/`neu`/`ltu`/`leu`/`gtu`/`geu`).
    pub fn parse_setp_cmp(&self) -> Option<CmpOp> {
        for m in &self.modifiers {
            match m.as_str() {
                "eq" | "equ" => return Some(CmpOp::Eq),
                "ne" | "neu" => return Some(CmpOp::Ne),
                "lt" | "ltu" | "lo" => return Some(CmpOp::Lt),
                "le" | "leu" | "ls" => return Some(CmpOp::Le),
                "gt" | "gtu" | "hi" => return Some(CmpOp::Gt),
                "ge" | "geu" | "hs" => return Some(CmpOp::Ge),
                _ => {}
            }
        }
        None
    }

    /// Parses the IEEE-754 floating-point rounding modifier (`rn`/`rni`, `rz`/`rzi`,
    /// `rm`/`rmi`, `rp`/`rpi`), defaulting to round-to-nearest-even (`FloatRoundMode::Rn`).
    pub fn parse_float_round_mode(&self) -> FloatRoundMode {
        for m in &self.modifiers {
            match m.as_str() {
                "rz" | "rzi" => return FloatRoundMode::Rz,
                "rm" | "rmi" => return FloatRoundMode::Rm,
                "rp" | "rpi" => return FloatRoundMode::Rp,
                "rn" | "rni" => return FloatRoundMode::Rn,
                _ => {}
            }
        }
        FloatRoundMode::Rn
    }
}

impl fmt::Display for PtxInst {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(g) = &self.guard {
            write!(f, "@{}{} ", if g.negated { "!" } else { "" }, g.pred_reg)?;
        }
        write!(f, "{}", self.full_mnemonic())?;
        if !self.operands.is_empty() {
            write!(f, " ")?;
            let is_call = self.opcode == "call";
            for (i, op) in self.operands.iter().enumerate() {
                if i > 0 {
                    write!(f, ", ")?;
                }
                if is_call && let Operand::Tuple(items) = op {
                    write!(f, "(")?;
                    for (j, item) in items.iter().enumerate() {
                        if j > 0 {
                            write!(f, ", ")?;
                        }
                        write!(f, "{item}")?;
                    }
                    write!(f, ")")?;
                } else {
                    write!(f, "{op}")?;
                }
            }
        }
        write!(f, ";")
    }
}

/// Lexical scope block `{ .reg ...; .shared ...; .param ...; stmts... }`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PtxScopeBlock {
    pub line: u32,
    pub regs: Vec<PtxRegDecl>,
    pub shared: Vec<PtxSmemDecl>,
    pub local_params: Vec<PtxParam>,
    pub local_syms: Vec<String>,
    pub stmts: Vec<PtxStmt>,
}

/// Statement inside a `.entry`, `.func`, or nested lexical scope block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PtxStmt {
    Label { line: u32, name: String },
    Pragma { line: u32, text: String },
    Scope(PtxScopeBlock),
    Inst(PtxInst),
}

/// Parsed `.func` device helper definition or external prototype.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PtxFunc {
    pub line: u32,
    pub is_extern: bool,
    pub ret_params: Vec<PtxParam>,
    pub name: String,
    pub params: Vec<PtxParam>,
    pub body: Option<PtxScopeBlock>,
}

/// Parsed `.entry` kernel definition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PtxEntry {
    pub name: String,
    pub params: Vec<PtxParam>,
    pub maxntid: Option<[u32; 3]>,
    pub reqntid: Option<[u32; 3]>,
    pub minnctapersm: Option<u32>,
    pub maxnreg: Option<u32>,
    pub explicit_cluster: bool,
    pub reqnctapercluster: Option<[u32; 3]>,
    pub regs: Vec<PtxRegDecl>,
    pub shared: Vec<PtxSmemDecl>,
    pub local_params: Vec<PtxParam>,
    pub local_syms: Vec<String>,
    pub stmts: Vec<PtxStmt>,
}

impl PtxModule {
    /// Formats this module back into valid `ptxas`-compatible canonical PTX text.
    pub fn format_ptx(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(".version {}\n", self.version));
        out.push_str(&format!(".target {}\n", self.target));
        out.push_str(&format!(".address_size {}\n\n", self.address_size));
        for sm in &self.extern_shared {
            out.push_str(&format_smem(sm));
            out.push('\n');
        }
        for dd in &self.data_decls {
            out.push_str(&format_data_decl(dd));
            out.push('\n');
        }
        for func in &self.funcs {
            format_func(&mut out, func);
        }
        for entry in &self.entries {
            out.push_str(&format!(".visible .entry {}(\n", entry.name));
            for (i, p) in entry.params.iter().enumerate() {
                let comma = if i + 1 < entry.params.len() { "," } else { "" };
                out.push_str(&format!("    {}{comma}\n", format_param(p)));
            }
            out.push_str(")\n");
            if let Some([x, y, z]) = entry.maxntid {
                out.push_str(&format!(".maxntid {x}, {y}, {z}\n"));
            }
            if let Some([x, y, z]) = entry.reqntid {
                out.push_str(&format!(".reqntid {x}, {y}, {z}\n"));
            }
            if let Some(m) = entry.minnctapersm {
                out.push_str(&format!(".minnctapersm {m}\n"));
            }
            if let Some(r) = entry.maxnreg {
                out.push_str(&format!(".maxnreg {r}\n"));
            }
            if entry.explicit_cluster {
                out.push_str(".explicitcluster\n");
            }
            if let Some([cx, cy, cz]) = entry.reqnctapercluster {
                out.push_str(&format!(".reqnctapercluster {cx}, {cy}, {cz}\n"));
            }
            out.push_str("{\n");
            format_body_contents(
                &mut out,
                &entry.regs,
                &entry.shared,
                &entry.local_params,
                &entry.stmts,
                1,
            );
            out.push_str("}\n");
        }
        out
    }

    pub fn entry(&self, name: &str) -> Option<&PtxEntry> {
        self.entries.iter().find(|e| e.name == name)
    }

    pub fn func(&self, name: &str) -> Option<&PtxFunc> {
        self.funcs.iter().find(|f| f.name == name)
    }
}

fn format_param(p: &PtxParam) -> String {
    let kind = if p.is_reg { ".reg" } else { ".param" };
    let mut s = String::from(kind);
    if let Some(a) = p.align
        && !p.is_ptr
    {
        s.push_str(&format!(" .align {a}"));
    }
    s.push_str(&format!(" .{}", p.dtype));
    if p.is_ptr {
        s.push_str(" .ptr");
        if let Some(a) = p.align {
            s.push_str(&format!(" .align {a}"));
        }
    }
    s.push_str(&format!(" {}", p.name));
    if let Some(len) = p.array_len {
        s.push_str(&format!("[{len}]"));
    }
    s
}

fn format_func(out: &mut String, func: &PtxFunc) {
    if func.is_extern {
        out.push_str(".extern ");
    }
    out.push_str(".func ");
    if !func.ret_params.is_empty() {
        out.push('(');
        for (i, rp) in func.ret_params.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            out.push_str(&format_param(rp));
        }
        out.push_str(") ");
    }
    out.push_str(&func.name);
    out.push('(');
    for (i, p) in func.params.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(&format_param(p));
    }
    out.push(')');
    if let Some(body) = &func.body {
        out.push_str("\n{\n");
        format_body_contents(
            out,
            &body.regs,
            &body.shared,
            &body.local_params,
            &body.stmts,
            1,
        );
        out.push_str("}\n");
    } else {
        out.push_str(";\n");
    }
}

fn format_body_contents(
    out: &mut String,
    regs: &[PtxRegDecl],
    shared: &[PtxSmemDecl],
    local_params: &[PtxParam],
    stmts: &[PtxStmt],
    indent: usize,
) {
    let pad = "    ".repeat(indent);
    for r in regs {
        if let Some(cnt) = r.count {
            out.push_str(&format!("{pad}.reg .{} {}<{}>;\n", r.dtype, r.prefix, cnt));
        } else {
            out.push_str(&format!("{pad}.reg .{} {};\n", r.dtype, r.prefix));
        }
    }
    for sm in shared {
        out.push_str(&pad);
        out.push_str(&format_smem(sm));
        out.push('\n');
    }
    for lp in local_params {
        out.push_str(&format!("{pad}{};\n", format_param(lp)));
    }
    for st in stmts {
        match st {
            PtxStmt::Label { name, .. } => out.push_str(&format!("{name}:\n")),
            PtxStmt::Pragma { text, .. } => out.push_str(&format!("{pad}.pragma \"{text}\";\n")),
            PtxStmt::Scope(blk) => {
                out.push_str(&format!("{pad}{{\n"));
                format_body_contents(
                    out,
                    &blk.regs,
                    &blk.shared,
                    &blk.local_params,
                    &blk.stmts,
                    indent + 1,
                );
                out.push_str(&format!("{pad}}}\n"));
            }
            PtxStmt::Inst(inst) => out.push_str(&format!("{pad}{inst}\n")),
        }
    }
}

fn format_smem(sm: &PtxSmemDecl) -> String {
    let ext = if sm.is_extern { ".extern " } else { "" };
    let cnt = match sm.count {
        Some(n) => format!("[{n}]"),
        None => "[]".to_string(),
    };
    format!(
        "{ext}.shared .align {} .{} {}{cnt};",
        sm.align, sm.elem_type, sm.name
    )
}

fn format_data_decl(dd: &PtxDataDecl) -> String {
    let sp = match dd.space {
        DataSpace::Const => ".const",
        DataSpace::Global => ".global",
    };
    let cnt = match dd.count {
        Some(n) => format!("[{n}]"),
        None => String::new(),
    };
    let mut s = format!(
        "{sp} .align {} .{} {}{cnt}",
        dd.align, dd.elem_type, dd.name
    );
    if let Some(bytes) = &dd.init_bytes {
        s.push_str(" = {");
        let eb = ptx_type_bytes(&dd.elem_type).unwrap_or(1) as usize;
        let n = bytes.len() / eb.max(1);
        for i in 0..n {
            if i > 0 {
                s.push_str(", ");
            }
            let val: u64 = match eb {
                1 => u64::from(bytes[i]),
                2 => u64::from(u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]])),
                4 => u64::from(u32::from_le_bytes([
                    bytes[4 * i],
                    bytes[4 * i + 1],
                    bytes[4 * i + 2],
                    bytes[4 * i + 3],
                ])),
                8 => u64::from_le_bytes([
                    bytes[8 * i],
                    bytes[8 * i + 1],
                    bytes[8 * i + 2],
                    bytes[8 * i + 3],
                    bytes[8 * i + 4],
                    bytes[8 * i + 5],
                    bytes[8 * i + 6],
                    bytes[8 * i + 7],
                ]),
                _ => u64::from(bytes[i]),
            };
            s.push_str(&val.to_string());
        }
        s.push('}');
    }
    s.push(';');
    s
}

/// Shared PTX storage-type byte width decoder (single source of truth for parser, ABI, and simulator).
pub fn ptx_type_bytes(ty: &str) -> Option<u32> {
    match ty {
        "b8" | "u8" | "s8" => Some(1),
        "b16" | "u16" | "s16" | "f16" | "bf16" => Some(2),
        "b32" | "u32" | "s32" | "f32" | "f16x2" | "bf16x2" => Some(4),
        "b64" | "u64" | "s64" | "f64" => Some(8),
        "b128" => Some(16),
        _ => None,
    }
}

/// Returns true iff `tok` is a PTX declaration storage dtype (including `.pred`).
pub fn is_ptx_storage_dtype(tok: &str) -> bool {
    tok == "pred"
        || matches!(ptx_type_bytes(tok), Some(1 | 2 | 4 | 8 | 16))
            && !matches!(tok, "f16x2" | "bf16x2")
}

/// Bit width of a scalar/pointer `.param` declaration dtype.
pub fn ptx_param_width_bits(dtype: &str) -> Option<u32> {
    ptx_type_bytes(dtype).map(|b| b * 8)
}

/// Decodes a commutative PTX `atom`/`red` operation modifier (`add`/`min`/`max`/`and`/`or`/`xor`/`inc`/`dec`).
pub fn parse_commutative_atomic_op(inst: &PtxInst) -> Option<AtomicOp> {
    inst.modifiers.iter().find_map(|m| match m.as_str() {
        "add" => Some(AtomicOp::Add),
        "min" => Some(AtomicOp::Min),
        "max" => Some(AtomicOp::Max),
        "and" => Some(AtomicOp::And),
        "or" => Some(AtomicOp::Or),
        "xor" => Some(AtomicOp::Xor),
        "inc" => Some(AtomicOp::Inc),
        "dec" => Some(AtomicOp::Dec),
        _ => None,
    })
}

/// Decodes the trailing dtype modifier of a commutative PTX `atom`/`red`, returning
/// `(dtype_name, width_bytes, op_supports_dtype)`.
pub fn parse_atomic_dtype(
    inst: &PtxInst,
    atomic_op: AtomicOp,
) -> Option<(&'static str, u32, bool)> {
    inst.modifiers.iter().rev().find_map(|m| match m.as_str() {
        "u32" => Some(("u32", 4u32, true)),
        "s32" => Some((
            "s32",
            4u32,
            matches!(atomic_op, AtomicOp::Add | AtomicOp::Min | AtomicOp::Max),
        )),
        "u64" => Some((
            "u64",
            8u32,
            matches!(
                atomic_op,
                AtomicOp::Add
                    | AtomicOp::Min
                    | AtomicOp::Max
                    | AtomicOp::And
                    | AtomicOp::Or
                    | AtomicOp::Xor
            ),
        )),
        "b32" => Some((
            "b32",
            4u32,
            matches!(atomic_op, AtomicOp::And | AtomicOp::Or | AtomicOp::Xor),
        )),
        "b64" => Some((
            "b64",
            8u32,
            matches!(atomic_op, AtomicOp::And | AtomicOp::Or | AtomicOp::Xor),
        )),
        "f32" => Some((
            "f32",
            4u32,
            matches!(atomic_op, AtomicOp::Add | AtomicOp::Min | AtomicOp::Max),
        )),
        "f16x2" => Some((
            "f16x2",
            4u32,
            matches!(atomic_op, AtomicOp::Add | AtomicOp::Min | AtomicOp::Max),
        )),
        "bf16x2" => Some((
            "bf16x2",
            4u32,
            matches!(atomic_op, AtomicOp::Add | AtomicOp::Min | AtomicOp::Max),
        )),
        "f16" => Some((
            "f16",
            2u32,
            matches!(atomic_op, AtomicOp::Add | AtomicOp::Min | AtomicOp::Max),
        )),
        "bf16" => Some((
            "bf16",
            2u32,
            matches!(atomic_op, AtomicOp::Add | AtomicOp::Min | AtomicOp::Max),
        )),
        _ => None,
    })
}

/// Shared PTX load/store vector element count (`v4` -> 4, `v2` -> 2, scalar -> 1).
pub fn ptx_vec_len(inst: &PtxInst) -> u32 {
    if inst.has_modifier("v4") {
        4
    } else if inst.has_modifier("v2") {
        2
    } else {
        1
    }
}

/// Shared PTX load/store element byte width decoded from the trailing type modifier.
pub fn ptx_elem_bytes(inst: &PtxInst) -> Option<u32> {
    inst.modifiers.iter().rev().find_map(|m| ptx_type_bytes(m))
}

/// Positively parsed canonical `sm_120`/`sm_120a` `mma.sync.aligned` instruction descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MmaDescriptor {
    pub kind: MmaKind,
    pub d_dtype: DType,
    pub a_dtype: DType,
    pub b_dtype: DType,
    pub c_dtype: DType,
}

fn parse_mma_dtype(tok: &str) -> Option<DType> {
    match tok {
        "f16" => Some(DType::F16),
        "bf16" => Some(DType::BF16),
        "f32" => Some(DType::F32),
        "e4m3" => Some(DType::E4M3),
        "e5m2" => Some(DType::E5M2),
        "e2m1" => Some(DType::E2M1),
        "ue4m3" => Some(DType::UE4M3),
        "ue8m0" => Some(DType::UE8M0),
        _ => None,
    }
}

impl MmaDescriptor {
    /// Strictly parses canonical `sm_120`/`sm_120a` `mma.sync.aligned...row.col.<D>.<A>.<B>.<C>[.<S>]`.
    /// Fails closed (`Err`) on unknown MMA shapes, layouts, or missing positional dtypes.
    pub fn parse(inst: &PtxInst) -> Result<Self, String> {
        if inst.opcode != "mma" || !inst.has_modifier("sync") || !inst.has_modifier("aligned") {
            return Err(format!(
                "non-canonical MMA mnemonic `{}`",
                inst.full_mnemonic()
            ));
        }
        // Locate `.row` followed immediately by `.col` to extract positional `<D>.<A>.<B>.<C>`.
        let layout_idx = inst
            .modifiers
            .windows(2)
            .position(|w| w[0] == "row" && w[1] == "col")
            .ok_or_else(|| {
                format!(
                    "canonical sm_120a MMA requires `.row.col` layout in `{}`",
                    inst.full_mnemonic()
                )
            })?;
        let d_tok = inst.modifiers.get(layout_idx + 2).map(String::as_str);
        let a_tok = inst.modifiers.get(layout_idx + 3).map(String::as_str);
        let b_tok = inst.modifiers.get(layout_idx + 4).map(String::as_str);
        let c_tok = inst.modifiers.get(layout_idx + 5).map(String::as_str);
        let (Some(d_s), Some(a_s), Some(b_s), Some(c_s)) = (d_tok, a_tok, b_tok, c_tok) else {
            return Err(format!(
                "MMA `{}` missing positional `.D.A.B.C` dtype modifiers after `.row.col`",
                inst.full_mnemonic()
            ));
        };
        let d_dtype =
            parse_mma_dtype(d_s).ok_or_else(|| format!("unsupported MMA D dtype `{d_s}`"))?;
        let a_dtype =
            parse_mma_dtype(a_s).ok_or_else(|| format!("unsupported MMA A dtype `{a_s}`"))?;
        let b_dtype =
            parse_mma_dtype(b_s).ok_or_else(|| format!("unsupported MMA B dtype `{b_s}`"))?;
        let c_dtype =
            parse_mma_dtype(c_s).ok_or_else(|| format!("unsupported MMA C dtype `{c_s}`"))?;

        let kind = if inst.has_modifier("m16n8k64")
            && inst.has_modifier("kind::mxf4nvf4")
            && inst.has_modifier("block_scale")
            && inst.has_modifier("scale_vec::4X")
            && a_dtype == DType::E2M1
            && b_dtype == DType::E2M1
            && inst.modifiers.get(layout_idx + 6).map(String::as_str) == Some("ue4m3")
        {
            MmaKind::M16N8K64NvFp4
        } else if inst.has_modifier("m16n8k32")
            && inst.has_modifier("kind::mxf8f6f4")
            && inst.has_modifier("block_scale")
            && inst.has_modifier("scale_vec::1X")
            && a_dtype == DType::E4M3
            && b_dtype == DType::E4M3
            && inst.modifiers.get(layout_idx + 6).map(String::as_str) == Some("ue8m0")
        {
            MmaKind::M16N8K32MxFp8
        } else if inst.has_modifier("m16n8k32")
            && !inst.has_modifier("block_scale")
            && matches!(a_dtype, DType::E4M3 | DType::E5M2)
            && matches!(b_dtype, DType::E4M3 | DType::E5M2)
        {
            MmaKind::M16N8K32Fp8 {
                a_is_e5m2: a_dtype == DType::E5M2,
                b_is_e5m2: b_dtype == DType::E5M2,
            }
        } else if inst.has_modifier("m16n8k16")
            && a_dtype == DType::BF16
            && b_dtype == DType::BF16
            && !inst.has_modifier("block_scale")
        {
            MmaKind::M16N8K16Bf16
        } else if inst.has_modifier("m16n8k16")
            && a_dtype == DType::F16
            && b_dtype == DType::F16
            && !inst.has_modifier("block_scale")
        {
            MmaKind::M16N8K16F16
        } else {
            return Err(format!(
                "unsupported canonical MMA variant `{}`",
                inst.full_mnemonic()
            ));
        };

        Ok(Self {
            kind,
            d_dtype,
            a_dtype,
            b_dtype,
            c_dtype,
        })
    }
}

/// Positively parsed canonical Hopper (`sm_90a`) `wgmma.mma_async.sync.aligned` descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WgmmaDescriptor {
    pub kind: WgmmaKind,
    pub d_dtype: DType,
    pub a_dtype: DType,
    pub b_dtype: DType,
    pub a_in_regs: bool,
    pub k_dim: u32,
}

impl WgmmaDescriptor {
    /// Strictly parses canonical `wgmma.mma_async.sync.aligned.m64nNk{16,32}.<D>.<A>.<B>`.
    pub fn parse(inst: &PtxInst) -> Result<Self, String> {
        if inst.opcode != "wgmma"
            || !inst.has_modifier("mma_async")
            || !inst.has_modifier("sync")
            || !inst.has_modifier("aligned")
        {
            return Err(format!(
                "non-canonical wgmma mnemonic `{}`",
                inst.full_mnemonic()
            ));
        }
        let Some((shape_idx, n_dim, k_dim)) =
            inst.modifiers.iter().enumerate().find_map(|(i, m)| {
                let rest = m.strip_prefix("m64n")?;
                let (n_str, k_str) = rest.split_once('k')?;
                let n: u32 = n_str.parse().ok()?;
                let k: u32 = k_str.parse().ok()?;
                Some((i, n, k))
            })
        else {
            return Err(format!(
                "wgmma `{}` missing canonical `m64nNkK` shape modifier",
                inst.full_mnemonic()
            ));
        };
        let d_tok = inst.modifiers.get(shape_idx + 1).map(String::as_str);
        let a_tok = inst.modifiers.get(shape_idx + 2).map(String::as_str);
        let b_tok = inst.modifiers.get(shape_idx + 3).map(String::as_str);
        let (Some(d_s), Some(a_s), Some(b_s)) = (d_tok, a_tok, b_tok) else {
            return Err(format!(
                "wgmma `{}` missing positional `.D.A.B` dtype modifiers",
                inst.full_mnemonic()
            ));
        };
        let d_dtype =
            parse_mma_dtype(d_s).ok_or_else(|| format!("unsupported wgmma D dtype `{d_s}`"))?;
        let a_dtype =
            parse_mma_dtype(a_s).ok_or_else(|| format!("unsupported wgmma A dtype `{a_s}`"))?;
        let b_dtype =
            parse_mma_dtype(b_s).ok_or_else(|| format!("unsupported wgmma B dtype `{b_s}`"))?;
        let input = match (k_dim, a_dtype, b_dtype) {
            (16, DType::BF16, DType::BF16) => WgmmaInputKind::Bf16,
            (16, DType::F16, DType::F16) => WgmmaInputKind::F16,
            (32, DType::E4M3 | DType::E5M2, DType::E4M3 | DType::E5M2) => WgmmaInputKind::Fp8 {
                a_is_e5m2: a_dtype == DType::E5M2,
                b_is_e5m2: b_dtype == DType::E5M2,
            },
            _ => {
                return Err(format!(
                    "unsupported wgmma shape/dtype combination `{}`",
                    inst.full_mnemonic()
                ));
            }
        };
        let kind = WgmmaKind { n_dim, input };
        if !matches!(n_dim, 8 | 16 | 32 | 64 | 128 | 256) {
            return Err(format!("unsupported wgmma N dimension `{n_dim}`"));
        }
        let a_in_regs = matches!(inst.operands.get(1), Some(Operand::Tuple(_)));
        Ok(Self {
            kind,
            d_dtype,
            a_dtype,
            b_dtype,
            a_in_regs,
            k_dim,
        })
    }
}
