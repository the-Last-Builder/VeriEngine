//! Typed-register canonical `.version 8.7` PTX builder targeting Hopper (`sm_90`/`sm_90a`)
//! and Blackwell (`sm_120a`) with structured control flow and compile-time power-of-2
//! shared-memory alignment.

use crate::ir_export::{CmpOp, DslInst, DslProgram, DslStmt, F32Operand, SpecialReg, U32Operand};
use crate::primitives::SwizzleLayout;
use std::fmt::{self, Write as _};

impl fmt::Display for U32Operand {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Reg(r) => write!(f, "{r}"),
            Self::Imm(v) => write!(f, "{v}"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ParamType {
    U64,
    U32,
    TensorMap,
}

/// Handle to a 128-byte `.param .align 64 .b8 <name>[128]` tensor-map descriptor parameter,
/// materialized into a 64-bit generic pointer register (`cvta.param.u64 %rd, <name>`) as required by
/// Hopper (`sm_90a`) and Blackwell (`sm_120a`) `cp.async.bulk.tensor`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorMapHandle {
    pub(crate) map_id: u32,
    name: String,
    reg: Reg64,
}

impl TensorMapHandle {
    /// Returns the PTX parameter name of this tensor-map descriptor.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the 64-bit generic pointer register holding this descriptor's address.
    pub fn reg(&self) -> Reg64 {
        self.reg
    }
}

impl fmt::Display for TensorMapHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.reg)
    }
}

/// Typed sub-allocated slice within an [`ExternSmemArena`], carrying its arena symbol,
/// aligned byte offset, and byte size.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SmemSlice {
    arena_name: String,
    offset: u32,
    size_bytes: u32,
    promote_align: Option<SmemAlign>,
}

impl SmemSlice {
    /// Returns the aligned byte offset of this slice from the start of its arena.
    pub fn offset(&self) -> u32 {
        self.offset
    }

    /// Returns the byte length reserved for this slice.
    pub fn size_bytes(&self) -> u32 {
        self.size_bytes
    }

    /// Computes the 32-bit CTA shared-memory address of this slice (`arena_base + offset`).
    pub fn addr(&self, kb: &mut KernelBuilder) -> Reg32 {
        if let Some(align) = self.promote_align {
            kb.declare_extern_shared(self.arena_name.clone(), align);
        }
        let base = kb.smem_symbol(&self.arena_name);
        if self.offset == 0 {
            base
        } else {
            kb.add_u32_imm(base, self.offset)
        }
    }
}

/// Aligned sub-allocator over a module-scope `.extern .shared .align <N> .b8 <name>[]` arena.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExternSmemArena {
    name: String,
    offset: u32,
    max_alloc_align: SmemAlign,
    auto_promote_align: bool,
}

impl ExternSmemArena {
    /// Declares `.extern .shared .align 128 .b8 {name}[];` on `kb` and starts an arena at offset 0.
    /// Subsequent [`Self::alloc`] calls with stricter alignment automatically promote the emitted
    /// `.extern .shared .align` directive when [`SmemSlice::addr`] or [`Self::base_addr`] is used.
    pub fn declare(kb: &mut KernelBuilder, name: impl Into<String>) -> Self {
        let name = name.into();
        kb.declare_extern_shared(name.clone(), SmemAlign::B128);
        Self {
            name,
            offset: 0,
            max_alloc_align: SmemAlign::B128,
            auto_promote_align: true,
        }
    }

    /// Declares `.extern .shared .align <align> .b8 {name}[];` on `kb` with an explicit fixed
    /// arena alignment and starts an arena at offset 0.
    pub fn declare_aligned(
        kb: &mut KernelBuilder,
        name: impl Into<String>,
        align: SmemAlign,
    ) -> Self {
        let name = name.into();
        kb.declare_extern_shared(name.clone(), align);
        Self {
            name,
            offset: 0,
            max_alloc_align: align,
            auto_promote_align: false,
        }
    }

    /// Returns the PTX symbol name of this `.extern .shared` arena.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Sub-allocates `bytes` aligned to `align`, returning a typed [`SmemSlice`].
    pub fn alloc(&mut self, bytes: u32, align: SmemAlign) -> SmemSlice {
        let a = align.bytes();
        let start = self.offset.saturating_add(a - 1) & !(a - 1);
        self.offset = start.saturating_add(bytes);
        if self.auto_promote_align {
            self.max_alloc_align = self.max_alloc_align.max(align);
        }
        SmemSlice {
            arena_name: self.name.clone(),
            offset: start,
            size_bytes: bytes,
            promote_align: self.auto_promote_align.then_some(align),
        }
    }

    /// Total byte size reserved across all sub-allocations in this arena.
    pub fn total_bytes(&self) -> u32 {
        self.offset
    }

    /// Loads the 32-bit CTA shared-memory base address of this dynamic arena.
    pub fn base_addr(&self, kb: &mut KernelBuilder) -> Reg32 {
        if self.auto_promote_align {
            kb.declare_extern_shared(self.name.clone(), self.max_alloc_align);
        }
        kb.smem_symbol(&self.name)
    }
}

/// Relaxed memory synchronization scope for global commutative atomics and reductions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtomicScope {
    /// CTA-wide synchronization scope (`.relaxed.cta`).
    Cta,
    /// Cluster-wide synchronization scope (`.relaxed.cluster`).
    Cluster,
    /// Device-wide synchronization scope (`.relaxed.gpu`).
    Gpu,
    /// System-wide synchronization scope (`.relaxed.sys`).
    Sys,
}

impl AtomicScope {
    /// Returns the canonical PTX relaxed scope modifier suffix (e.g., `.relaxed.gpu`).
    pub const fn ptx_suffix(self) -> &'static str {
        match self {
            Self::Cta => ".relaxed.cta",
            Self::Cluster => ".relaxed.cluster",
            Self::Gpu => ".relaxed.gpu",
            Self::Sys => ".relaxed.sys",
        }
    }

    const fn scope_name(self) -> &'static str {
        match self {
            Self::Cta => "cta",
            Self::Cluster => "cluster",
            Self::Gpu => "gpu",
            Self::Sys => "sys",
        }
    }
}

fn format_ptr_offset(ptr: Reg64, byte_offset: i32) -> String {
    if byte_offset == 0 {
        format!("[{ptr}]")
    } else if byte_offset > 0 {
        format!("[{ptr} + {byte_offset}]")
    } else {
        format!("[{ptr} - {}]", i64::from(byte_offset).unsigned_abs())
    }
}

/// Compile-time power-of-2 shared-memory alignment in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SmemAlign {
    /// 4-byte alignment.
    B4 = 4,
    /// 8-byte alignment.
    B8 = 8,
    /// 16-byte alignment.
    B16 = 16,
    /// 32-byte alignment.
    B32 = 32,
    /// 64-byte alignment.
    B64 = 64,
    /// 128-byte alignment.
    B128 = 128,
    /// 256-byte alignment (matches `Xor32B` hardware TMA physical swizzle period).
    B256 = 256,
    /// 512-byte alignment (matches `Xor64B` hardware TMA physical swizzle period).
    B512 = 512,
    /// 1024-byte alignment (matches `Xor128B` hardware TMA physical swizzle period).
    B1024 = 1024,
}

impl SmemAlign {
    /// Returns the alignment in bytes.
    pub const fn bytes(self) -> u32 {
        self as u32
    }
}

macro_rules! define_reg {
    ($(#[$meta:meta])* $vis:vis $name:ident, $prefix:literal) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
        $vis struct $name(pub(crate) u32);

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}{}", $prefix, self.0)
            }
        }
    };
}

define_reg!(
    /// Typed 1-bit predicate virtual register handle (`%pN`).
    pub Pred, "%p"
);
define_reg!(
    /// Internal 16-bit virtual register handle (`%hN`).
    pub(crate) Reg16, "%h"
);
define_reg!(
    /// Typed 32-bit integer/bit virtual register handle (`%rN`).
    pub Reg32, "%r"
);
define_reg!(
    /// Typed 64-bit integer/address virtual register handle (`%rdN`).
    pub Reg64, "%rd"
);
define_reg!(
    /// Typed 32-bit IEEE-754 `f32` virtual register handle (`%fN`).
    pub RegF32, "%f"
);

/// Handle to a statically declared `.shared` memory symbol and its compile-time layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SmemRegion {
    pub(crate) name: String,
    pub(crate) align: SmemAlign,
    pub(crate) elem_type: String,
    pub(crate) elem_bytes: u32,
    pub(crate) is_extern: bool,
    pub(crate) count: u32,
    pub(crate) size_bytes: u32,
}

impl SmemRegion {
    /// Returns the PTX symbol name of this shared-memory region.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the declared alignment of this region in bytes.
    pub fn align(&self) -> u32 {
        self.align.bytes()
    }

    /// Returns the total byte footprint of this region.
    pub fn size_bytes(&self) -> u32 {
        self.size_bytes
    }
}

/// Deterministic structured builder for canonical Hopper (`sm_90`/`sm_90a`) and Blackwell
/// (`sm_120a`) PTX kernels.
#[derive(Clone, Debug)]
pub struct KernelBuilder {
    program: DslProgram,
    scopes: Vec<Vec<DslStmt>>,
    next_site: u32,
    ir_complete: bool,
    body: Vec<String>,
    next_label: u32,
    done_label: String,
    has_done_label: bool,
}

impl KernelBuilder {
    fn with_target(entry_name: impl Into<String>, target_sm: &'static str) -> Self {
        Self {
            program: DslProgram {
                entry: entry_name.into(),
                target_sm,
                ..DslProgram::default()
            },
            scopes: Vec::new(),
            next_site: 1, // Site zero is reserved for program-level diagnostics.
            ir_complete: true,
            body: Vec::new(),
            next_label: 0,
            done_label: "L_DONE".to_string(),
            has_done_label: false,
        }
    }

    /// Starts building a canonical `.visible .entry <entry_name>` PTX kernel targeting `sm_120a`.
    pub fn new(entry_name: impl Into<String>) -> Self {
        Self::with_target(entry_name, "sm_120a")
    }

    /// Starts building a canonical `.visible .entry <entry_name>` PTX kernel targeting Hopper `sm_90`.
    pub fn new_sm90(entry_name: impl Into<String>) -> Self {
        Self::with_target(entry_name, "sm_90")
    }

    /// Starts building a canonical `.visible .entry <entry_name>` PTX kernel targeting Hopper `sm_90a`.
    pub fn new_sm90a(entry_name: impl Into<String>) -> Self {
        Self::with_target(entry_name, "sm_90a")
    }

    /// Sets the entry-level `.maxnreg <max_regs>` PTX launch directive (e.g. for warp-specialized
    /// kernels pairing launch-time register bounds with `setmaxnreg.dec` / `setmaxnreg.inc`).
    pub fn maxnreg(&mut self, max_regs: u32) {
        assert!(
            (24..=255).contains(&max_regs) && max_regs.is_multiple_of(8),
            "PTX register budget must be a multiple of 8 in 24..=255, got {max_regs}"
        );
        self.program.maxnreg = Some(max_regs);
    }

    /// Declares a `.param .u64` pointer parameter and loads it into a [`Reg64`] via `ld.param.u64`.
    pub fn param_ptr(&mut self, name: impl Into<String>) -> Reg64 {
        let name = name.into();
        let param_id = self.program.params.len() as u32;
        self.program.params.push((ParamType::U64, name.clone()));
        let r = self.alloc_rd();
        self.emit_inst(
            DslInst::LoadParamU64 {
                dst_rd: r,
                param_id,
            },
            format!("ld.param.u64 {r}, [{name}];"),
        );
        r
    }

    /// Declares a `.param .u32` scalar parameter and loads it into a [`Reg32`] via `ld.param.u32`.
    pub fn param_u32(&mut self, name: impl Into<String>) -> Reg32 {
        let name = name.into();
        let param_id = self.program.params.len() as u32;
        self.program.params.push((ParamType::U32, name.clone()));
        let r = self.alloc_r();
        self.emit_inst(
            DslInst::LoadParamU32 { dst_r: r, param_id },
            format!("ld.param.u32 {r}, [{name}];"),
        );
        r
    }

    /// Declares a 128-byte `.param .align 64 .b8 {name}[128]` tensor-map descriptor parameter
    /// and materializes its generic 64-bit pointer into a `%rd` register via `cvta.param.u64`
    /// for `cp.async.bulk.tensor`.
    pub fn param_tensor_map(&mut self, name: impl Into<String>) -> TensorMapHandle {
        let name = name.into();
        let map_id = self
            .program
            .params
            .iter()
            .filter(|(kind, _)| *kind == ParamType::TensorMap)
            .count() as u32;
        let param_id = self.program.params.len() as u32;
        self.program
            .params
            .push((ParamType::TensorMap, name.clone()));
        let reg = self.alloc_rd();
        self.emit_inst(
            DslInst::LoadParamTensorMap {
                dst_rd: reg,
                param_id,
            },
            format!("cvta.param.u64 {reg}, {name};"),
        );
        TensorMapHandle { name, reg, map_id }
    }

    /// Declares a module-scope `.extern .shared .align <align> .b8 <name>[];` dynamic arena.
    /// Idempotent when called repeatedly with the same `name`, retaining `max(align)`.
    /// Distinct arena names are all preserved in declaration order so no `.extern .shared`
    /// symbol is silently dropped.
    pub(crate) fn declare_extern_shared(&mut self, name: impl Into<String>, align: SmemAlign) {
        let name = name.into();
        if let Some(region) = self
            .program
            .shared
            .iter_mut()
            .find(|s| s.is_extern && s.name == name)
        {
            region.align = region.align.max(align);
        } else {
            self.program.shared.push(SmemRegion {
                name,
                align,
                elem_type: "b8".into(),
                elem_bytes: 1,
                count: 0,
                size_bytes: 0,
                is_extern: true,
            });
        }
    }

    /// Declares a static `.shared` array of `count` elements (`elem_bytes` each) with power-of-2 alignment.
    pub fn declare_shared(
        &mut self,
        name: impl Into<String>,
        align: SmemAlign,
        elem_type: impl Into<String>,
        elem_bytes: u32,
        count: u32,
    ) -> SmemRegion {
        let a = align.bytes();
        let size_bytes = count.saturating_mul(elem_bytes);
        let aligned = (self.program.static_smem_bytes.saturating_add(a - 1)) & !(a - 1);
        self.program.static_smem_bytes = aligned.saturating_add(size_bytes);
        let reg = SmemRegion {
            name: name.into(),
            align,
            elem_type: elem_type.into(),
            elem_bytes,
            count,
            size_bytes,
            is_extern: false,
        };
        if !matches!(reg.elem_type.as_str(), "b8" | "b64" | "f32" | "u32") {
            self.ir_complete = false;
        }
        self.program.shared.push(reg.clone());
        reg
    }

    /// Returns the cumulative aligned byte footprint of all statically declared `.shared` regions.
    pub fn static_smem_bytes(&self) -> u32 {
        self.program.static_smem_bytes
    }

    pub(crate) fn alloc_p(&mut self) -> Pred {
        let id = self.program.regs.p;
        self.program.regs.p += 1;
        Pred(id)
    }

    pub(crate) fn alloc_h(&mut self) -> Reg16 {
        let id = self.program.regs.h;
        self.program.regs.h += 1;
        Reg16(id)
    }

    pub(crate) fn alloc_r(&mut self) -> Reg32 {
        let id = self.program.regs.r;
        self.program.regs.r += 1;
        Reg32(id)
    }

    pub(crate) fn alloc_rd(&mut self) -> Reg64 {
        let id = self.program.regs.rd;
        self.program.regs.rd += 1;
        Reg64(id)
    }

    pub(crate) fn alloc_f(&mut self) -> RegF32 {
        let id = self.program.regs.f;
        self.program.regs.f += 1;
        RegF32(id)
    }

    pub(crate) fn fresh_label(&mut self, prefix: &str) -> String {
        let id = self.next_label;
        self.next_label += 1;
        format!("L_{prefix}_{id}")
    }

    // Raw PTX is never silently omitted from a successful IR export.
    pub(crate) fn emit_raw(&mut self, line: impl Into<String>) {
        self.ir_complete = false;
        self.emit_ptx(line);
    }

    // For additional lines of a single canonical instruction or control-flow statement.
    pub(crate) fn emit_ptx(&mut self, line: impl Into<String>) {
        self.body.push(format!("    {}", line.into()));
    }

    fn site_id(&mut self) -> u32 {
        let id = self.next_site;
        self.next_site += 1;
        id
    }

    fn record(&mut self, stmt: DslStmt) {
        self.scopes
            .last_mut()
            .unwrap_or(&mut self.program.body)
            .push(stmt);
    }

    pub(crate) fn emit_inst(&mut self, inst: DslInst, line: impl Into<String>) {
        let site_id = self.site_id();
        self.record(DslStmt::Inst { site_id, inst });
        self.emit_ptx(line);
    }

    fn scope(&mut self, emit: impl FnOnce(&mut Self)) -> Vec<DslStmt> {
        self.scopes.push(Vec::new());
        emit(self);
        self.scopes.pop().unwrap_or_else(|| {
            self.ir_complete = false;
            Vec::new()
        })
    }

    pub(crate) fn emit_label(&mut self, label: &str) {
        self.body.push(format!("{label}:"));
    }

    // --- Hardware coordinate readers ---

    fn read_special(&mut self, reg: SpecialReg) -> Reg32 {
        let source = match reg {
            SpecialReg::TidX => "%tid.x",
            SpecialReg::TidY => "%tid.y",
            SpecialReg::TidZ => "%tid.z",
            SpecialReg::LaneId => "%laneid",
            SpecialReg::CtaIdX => "%ctaid.x",
            SpecialReg::CtaIdY => "%ctaid.y",
            SpecialReg::CtaIdZ => "%ctaid.z",
            SpecialReg::NCtaIdX => "%nctaid.x",
            SpecialReg::NCtaIdY => "%nctaid.y",
            SpecialReg::NCtaIdZ => "%nctaid.z",
        };
        let dst_r = self.alloc_r();
        let inst = DslInst::ReadSpecial { dst_r, reg };
        self.emit_inst(inst, format!("mov.u32 {dst_r}, {source};"));
        dst_r
    }

    /// Reads thread X coordinate (`mov.u32 %r, %tid.x`).
    pub fn tid_x(&mut self) -> Reg32 {
        self.read_special(SpecialReg::TidX)
    }

    /// Reads warp lane index (`mov.u32 %r, %laneid`).
    pub fn laneid(&mut self) -> Reg32 {
        self.read_special(SpecialReg::LaneId)
    }

    /// Computes the 32-thread warp index within a 1D CTA (`%tid.x >> 5`).
    pub fn warpid(&mut self) -> Reg32 {
        let tid = self.tid_x();
        self.shr_u32_imm(tid, 5)
    }

    /// Computes the 128-thread warpgroup index within a 1D CTA (`%tid.x >> 7`).
    pub fn warpgroup_id(&mut self) -> Reg32 {
        let tid = self.tid_x();
        self.shr_u32_imm(tid, 7)
    }

    /// Elects a single active lane in the full warp (`elect.sync _|%p, 0xffffffff`).
    pub fn elect_sync(&mut self) -> Pred {
        let p = self.alloc_p();
        self.emit_raw(format!("elect.sync _|{p}, 0xffffffff;"));
        p
    }

    /// Computes bitwise predicate conjunction (`and.pred`).
    pub fn and_pred(&mut self, a: Pred, b: Pred) -> Pred {
        let p = self.alloc_p();
        self.emit_inst(
            DslInst::AndPred {
                dst_p: p,
                lhs_p: a,
                rhs_p: b,
            },
            format!("and.pred {p}, {a}, {b};"),
        );
        p
    }

    /// Computes bitwise predicate disjunction (`or.pred`).
    pub fn or_pred(&mut self, a: Pred, b: Pred) -> Pred {
        let p = self.alloc_p();
        self.emit_inst(
            DslInst::OrPred {
                dst_p: p,
                lhs_p: a,
                rhs_p: b,
            },
            format!("or.pred {p}, {a}, {b};"),
        );
        p
    }

    /// Computes predicate exclusive disjunction (`xor.pred`).
    pub fn xor_pred(&mut self, a: Pred, b: Pred) -> Pred {
        let p = self.alloc_p();
        self.emit_raw(format!("xor.pred {p}, {a}, {b};"));
        p
    }

    /// Reads CTA X coordinate (`mov.u32 %r, %ctaid.x`).
    pub fn ctaid_x(&mut self) -> Reg32 {
        self.read_special(SpecialReg::CtaIdX)
    }

    /// Reads CTA Y coordinate (`mov.u32 %r, %ctaid.y`).
    pub fn ctaid_y(&mut self) -> Reg32 {
        self.read_special(SpecialReg::CtaIdY)
    }

    /// Reads CTA Z coordinate (`mov.u32 %r, %ctaid.z`).
    pub fn ctaid_z(&mut self) -> Reg32 {
        self.read_special(SpecialReg::CtaIdZ)
    }

    /// Reads grid X dimension (`mov.u32 %r, %nctaid.x`).
    pub fn nctaid_x(&mut self) -> Reg32 {
        self.read_special(SpecialReg::NCtaIdX)
    }

    /// Reads grid Y dimension (`mov.u32 %r, %nctaid.y`).
    pub fn nctaid_y(&mut self) -> Reg32 {
        self.read_special(SpecialReg::NCtaIdY)
    }

    /// Reads grid Z dimension (`mov.u32 %r, %nctaid.z`).
    pub fn nctaid_z(&mut self) -> Reg32 {
        self.read_special(SpecialReg::NCtaIdZ)
    }

    /// Reads this CTA's linear rank within its cluster (`mov.u32 %r, %cluster_ctarank`).
    pub fn cluster_ctarank(&mut self) -> Reg32 {
        let r = self.alloc_r();
        self.emit_raw(format!("mov.u32 {r}, %cluster_ctarank;"));
        r
    }

    // --- Integer & 64-bit address arithmetic ---

    /// Materializes a 32-bit unsigned immediate (`mov.u32`).
    pub fn const_u32(&mut self, v: u32) -> Reg32 {
        let r = self.alloc_r();
        self.emit_inst(
            DslInst::MovU32 {
                dst_r: r,
                src_u32: U32Operand::Imm(v),
            },
            format!("mov.u32 {r}, {v};"),
        );
        r
    }

    /// Overwrites an existing 32-bit integer register `dst` with `src` (`mov.u32`).
    pub fn assign_u32(&mut self, dst: Reg32, src: Reg32) {
        self.emit_inst(
            DslInst::MovU32 {
                dst_r: dst,
                src_u32: U32Operand::Reg(src),
            },
            format!("mov.u32 {dst}, {src};"),
        );
    }

    /// Loads the 32-bit CTA shared-memory base address of `region` (`mov.u32 %r, <symbol>`).
    pub fn smem_base(&mut self, region: &SmemRegion) -> Reg32 {
        self.smem_symbol(region.name())
    }

    pub(crate) fn region_id(&mut self, name: &str) -> u32 {
        if let Some(i) = self
            .program
            .shared
            .iter()
            .position(|region| region.name == name)
        {
            i as u32
        } else {
            self.ir_complete = false;
            0
        }
    }

    fn smem_symbol(&mut self, name: &str) -> Reg32 {
        let region_id = self.region_id(name);
        let r = self.alloc_r();
        self.emit_inst(
            DslInst::SmemBase {
                dst_r: r,
                region_id,
            },
            format!("mov.u32 {r}, {name};"),
        );
        r
    }

    /// Adds two 32-bit unsigned registers (`add.u32`).
    pub fn add_u32(&mut self, a: Reg32, b: Reg32) -> Reg32 {
        let r = self.alloc_r();
        self.emit_inst(
            DslInst::AddU32 {
                dst_r: r,
                lhs_r: a,
                rhs_u32: U32Operand::Reg(b),
            },
            format!("add.u32 {r}, {a}, {b};"),
        );
        r
    }

    /// Adds a 32-bit unsigned immediate to `a` (`add.u32`).
    pub fn add_u32_imm(&mut self, a: Reg32, c: u32) -> Reg32 {
        let r = self.alloc_r();
        self.emit_inst(
            DslInst::AddU32 {
                dst_r: r,
                lhs_r: a,
                rhs_u32: U32Operand::Imm(c),
            },
            format!("add.u32 {r}, {a}, {c};"),
        );
        r
    }

    /// Subtracts `b` from `a` (`sub.u32`).
    pub fn sub_u32(&mut self, a: Reg32, b: Reg32) -> Reg32 {
        let r = self.alloc_r();
        self.emit_inst(
            DslInst::SubU32 {
                dst_r: r,
                lhs_r: a,
                rhs_u32: U32Operand::Reg(b),
            },
            format!("sub.u32 {r}, {a}, {b};"),
        );
        r
    }

    /// Subtracts a signed 32-bit immediate from `a` (`sub.s32`).
    pub fn sub_s32_imm(&mut self, a: Reg32, c: i32) -> Reg32 {
        let r = self.alloc_r();
        self.emit_raw(format!("sub.s32 {r}, {a}, {c};"));
        r
    }

    /// Clamps signed 32-bit register `a` below at zero (`max.s32 %r, a, 0`).
    pub fn max_s32_zero(&mut self, a: Reg32) -> Reg32 {
        let r = self.alloc_r();
        self.emit_raw(format!("max.s32 {r}, {a}, 0;"));
        r
    }

    /// Computes the unsigned minimum of `a` and `b` (`min.u32`).
    pub fn min_u32(&mut self, a: Reg32, b: Reg32) -> Reg32 {
        let r = self.alloc_r();
        self.emit_inst(
            DslInst::MinU32 {
                dst_r: r,
                lhs_r: a,
                rhs_r: b,
            },
            format!("min.u32 {r}, {a}, {b};"),
        );
        r
    }

    /// Computes the low 32 bits of `a * b` (`mul.lo.u32`).
    pub fn mul_lo_u32(&mut self, a: Reg32, b: Reg32) -> Reg32 {
        let r = self.alloc_r();
        self.emit_inst(
            DslInst::MulLoU32 {
                dst_r: r,
                lhs_r: a,
                rhs_u32: U32Operand::Reg(b),
            },
            format!("mul.lo.u32 {r}, {a}, {b};"),
        );
        r
    }

    /// Computes the low 32 bits of `a * c` (`mul.lo.u32`).
    pub fn mul_lo_u32_imm(&mut self, a: Reg32, c: u32) -> Reg32 {
        let r = self.alloc_r();
        self.emit_inst(
            DslInst::MulLoU32 {
                dst_r: r,
                lhs_r: a,
                rhs_u32: U32Operand::Imm(c),
            },
            format!("mul.lo.u32 {r}, {a}, {c};"),
        );
        r
    }

    /// Computes the low 32 bits of `a * b + c` (`mad.lo.u32`).
    pub fn mad_lo_u32(&mut self, a: Reg32, b: Reg32, c: Reg32) -> Reg32 {
        let r = self.alloc_r();
        self.emit_inst(
            DslInst::MadLoU32 {
                dst_r: r,
                a_r: a,
                b_u32: U32Operand::Reg(b),
                c_r: c,
            },
            format!("mad.lo.u32 {r}, {a}, {b}, {c};"),
        );
        r
    }

    /// Computes the low 32 bits of `a * c + b` (`mad.lo.u32`).
    pub fn mad_lo_u32_imm(&mut self, a: Reg32, c: u32, b: Reg32) -> Reg32 {
        let r = self.alloc_r();
        self.emit_inst(
            DslInst::MadLoU32 {
                dst_r: r,
                a_r: a,
                b_u32: U32Operand::Imm(c),
                c_r: b,
            },
            format!("mad.lo.u32 {r}, {a}, {c}, {b};"),
        );
        r
    }

    /// Logical right-shifts `a` by `bits` (`shr.u32`).
    pub fn shr_u32_imm(&mut self, a: Reg32, bits: u32) -> Reg32 {
        let r = self.alloc_r();
        self.emit_inst(
            DslInst::ShrU32 {
                dst_r: r,
                src_r: a,
                shift: bits,
            },
            format!("shr.u32 {r}, {a}, {bits};"),
        );
        r
    }

    /// Left-shifts `a` by `bits` (`shl.b32`).
    pub fn shl_b32_imm(&mut self, a: Reg32, bits: u32) -> Reg32 {
        let r = self.alloc_r();
        self.emit_inst(
            DslInst::ShlB32 {
                dst_r: r,
                src_r: a,
                shift: bits,
            },
            format!("shl.b32 {r}, {a}, {bits};"),
        );
        r
    }

    /// Bitwise-ANDs `a` with immediate `mask` (`and.b32`).
    pub fn and_b32_imm(&mut self, a: Reg32, mask: u32) -> Reg32 {
        let r = self.alloc_r();
        self.emit_inst(
            DslInst::AndB32 {
                dst_r: r,
                src_r: a,
                mask,
            },
            format!("and.b32 {r}, {a}, {mask};"),
        );
        r
    }

    /// Bitwise-XORs `a` and `b` (`xor.b32`).
    pub fn xor_b32(&mut self, a: Reg32, b: Reg32) -> Reg32 {
        let r = self.alloc_r();
        self.emit_inst(
            DslInst::XorB32 {
                dst_r: r,
                lhs_r: a,
                rhs_u32: U32Operand::Reg(b),
            },
            format!("xor.b32 {r}, {a}, {b};"),
        );
        r
    }

    /// Bitwise-XORs `a` with immediate `mask` in place (`xor.b32`).
    pub fn xor_b32_imm_into(&mut self, dst: Reg32, a: Reg32, mask: u32) {
        self.emit_inst(
            DslInst::XorB32 {
                dst_r: dst,
                lhs_r: a,
                rhs_u32: U32Operand::Imm(mask),
            },
            format!("xor.b32 {dst}, {a}, {mask};"),
        );
    }

    /// Widening unsigned multiply `u32 * u32 -> u64` (`mul.wide.u32`).
    pub fn mul_wide_u32(&mut self, a: Reg32, b: Reg32) -> Reg64 {
        let rd = self.alloc_rd();
        self.emit_inst(
            DslInst::MulWideU32 {
                dst_rd: rd,
                lhs_r: a,
                rhs_u32: U32Operand::Reg(b),
            },
            format!("mul.wide.u32 {rd}, {a}, {b};"),
        );
        rd
    }

    /// Widening unsigned multiply by immediate `c` (`cvt.u64.u32` when `c == 1`, else `mul.wide.u32`).
    pub fn mul_wide_u32_imm(&mut self, a: Reg32, c: u32) -> Reg64 {
        let rd = self.alloc_rd();
        if c == 1 {
            self.emit_inst(
                DslInst::CvtU64U32 {
                    dst_rd: rd,
                    src_r: a,
                },
                format!("cvt.u64.u32 {rd}, {a};"),
            );
        } else {
            self.emit_inst(
                DslInst::MulWideU32 {
                    dst_rd: rd,
                    lhs_r: a,
                    rhs_u32: U32Operand::Imm(c),
                },
                format!("mul.wide.u32 {rd}, {a}, {c};"),
            );
        }
        rd
    }

    /// Widening signed multiply `s32 * imm -> s64` (`mul.wide.s32`).
    pub fn mul_wide_s32_imm(&mut self, a: Reg32, c: i32) -> Reg64 {
        let rd = self.alloc_rd();
        self.emit_raw(format!("mul.wide.s32 {rd}, {a}, {c};"));
        rd
    }

    /// Widening unsigned multiply-add `a * b + acc` (`mad.wide.u32`).
    pub fn mad_wide_u32(&mut self, a: Reg32, b: Reg32, acc: Reg64) -> Reg64 {
        let rd = self.alloc_rd();
        self.emit_raw(format!("mad.wide.u32 {rd}, {a}, {b}, {acc};"));
        rd
    }

    /// Widening unsigned multiply-add `a * c + acc` (`mad.wide.u32`).
    pub fn mad_wide_u32_imm(&mut self, a: Reg32, c: u32, acc: Reg64) -> Reg64 {
        let rd = self.alloc_rd();
        self.emit_raw(format!("mad.wide.u32 {rd}, {a}, {c}, {acc};"));
        rd
    }

    fn select_u32(&mut self, dst_r: Reg32, a_u32: U32Operand, b_u32: U32Operand, pred: Pred) {
        self.emit_inst(
            DslInst::SelpU32 {
                dst_r,
                a_u32,
                b_u32,
                pred,
            },
            format!("selp.u32 {dst_r}, {a_u32}, {b_u32}, {pred};"),
        );
    }

    /// Selects `a` when predicate `p` is true, else `b` (`selp.u32`).
    pub fn selp_u32(&mut self, a: Reg32, b: Reg32, p: Pred) -> Reg32 {
        let r = self.alloc_r();
        self.selp_u32_into(r, a, b, p);
        r
    }

    /// Selects immediate `a` when predicate `p` is true, else `b` (`selp.u32`).
    pub fn selp_u32_imm(&mut self, a: u32, b: u32, p: Pred) -> Reg32 {
        let r = self.alloc_r();
        self.select_u32(r, U32Operand::Imm(a), U32Operand::Imm(b), p);
        r
    }

    /// Writes `a` into `dst` when predicate `p` is true, else `b` (`selp.u32`).
    pub fn selp_u32_into(&mut self, dst: Reg32, a: Reg32, b: Reg32, p: Pred) {
        self.select_u32(dst, U32Operand::Reg(a), U32Operand::Reg(b), p);
    }

    /// Writes immediate `a` into `dst` when predicate `p` is true, else register `b` (`selp.u32`).
    pub fn selp_u32_imm_into(&mut self, dst: Reg32, a: u32, b: Reg32, p: Pred) {
        self.select_u32(dst, U32Operand::Imm(a), U32Operand::Reg(b), p);
    }

    /// Selects `a` when predicate `p` is true, else `b` (`selp.f32`).
    pub fn selp_f32(&mut self, a: RegF32, b: RegF32, p: Pred) -> RegF32 {
        let f = self.alloc_f();
        self.emit_inst(
            DslInst::SelpF32 {
                dst_f: f,
                a_f32: F32Operand::Reg(a),
                b_f: b,
                pred: p,
            },
            format!("selp.f32 {f}, {a}, {b}, {p};"),
        );
        f
    }

    /// Selects bit-exact `f32` immediate `a` when predicate `p` is true, else `b` (`selp.f32`).
    pub fn selp_f32_imm(&mut self, a: f32, b: RegF32, p: Pred) -> RegF32 {
        let f = self.alloc_f();
        let bits = a.to_bits();
        self.emit_inst(
            DslInst::SelpF32 {
                dst_f: f,
                a_f32: F32Operand::Bits(bits),
                b_f: b,
                pred: p,
            },
            format!("selp.f32 {f}, 0f{bits:08x}, {b}, {p};"),
        );
        f
    }

    /// Adds two 64-bit unsigned registers (`add.u64`).
    pub fn add_u64(&mut self, a: Reg64, b: Reg64) -> Reg64 {
        let rd = self.alloc_rd();
        self.emit_inst(
            DslInst::AddU64 {
                dst_rd: rd,
                lhs_rd: a,
                rhs_rd: b,
            },
            format!("add.u64 {rd}, {a}, {b};"),
        );
        rd
    }

    /// Adds a 64-bit unsigned immediate to `a` (`add.u64`).
    pub fn add_u64_imm(&mut self, a: Reg64, c: u64) -> Reg64 {
        let rd = self.alloc_rd();
        self.emit_inst(
            DslInst::AddU64Imm {
                dst_rd: rd,
                lhs_rd: a,
                imm64: c,
            },
            format!("add.u64 {rd}, {a}, {c};"),
        );
        rd
    }

    /// Computes reusable 64-bit byte offset `row * row_bytes + col * elem_bytes`.
    pub fn byte_offset_2d(
        &mut self,
        row: Reg32,
        row_bytes: u32,
        col: Reg32,
        elem_bytes: u32,
    ) -> Reg64 {
        let r_off = self.mul_wide_u32_imm(row, row_bytes);
        self.mad_wide_u32_imm(col, elem_bytes, r_off)
    }

    /// Computes overflow-free 64-bit byte address `base + row * row_bytes + col * elem_bytes`.
    pub fn global_addr_2d(
        &mut self,
        base: Reg64,
        row: Reg32,
        row_bytes: u32,
        col: Reg32,
        elem_bytes: u32,
    ) -> Reg64 {
        let off = self.byte_offset_2d(row, row_bytes, col, elem_bytes);
        self.add_u64(base, off)
    }

    /// Computes overflow-free 64-bit byte address `base + idx * elem_bytes`.
    pub fn global_addr_1d(&mut self, base: Reg64, idx: Reg32, elem_bytes: u32) -> Reg64 {
        let off = self.mul_wide_u32_imm(idx, elem_bytes);
        self.add_u64(base, off)
    }

    // --- Global & shared memory loads / stores ---

    /// Loads one `f32` value from global memory (`ld.global.f32`).
    pub fn ld_global_f32(&mut self, addr: Reg64) -> RegF32 {
        let f = self.alloc_f();
        self.emit_inst(
            DslInst::LdGlobalF32 {
                dst_f: f,
                addr_rd: addr,
            },
            format!("ld.global.f32 {f}, [{addr}];"),
        );
        f
    }

    /// Loads one `bf16` value from global memory and converts it to `f32` (`ld.global.b16` + `cvt.f32.bf16`).
    pub fn ld_global_bf16_as_f32(&mut self, addr: Reg64) -> RegF32 {
        let h = self.alloc_h();
        let f = self.alloc_f();
        self.emit_inst(
            DslInst::LdGlobalBf16ToF32 {
                dst_f: f,
                tmp_h: h,
                addr_rd: addr,
            },
            format!("ld.global.b16 {h}, [{addr}];"),
        );
        self.emit_ptx(format!("cvt.f32.bf16 {f}, {h};"));
        f
    }

    /// Loads one `u32` value from global memory (`ld.global.u32`).
    pub fn ld_global_u32(&mut self, addr: Reg64) -> Reg32 {
        let r = self.alloc_r();
        self.emit_raw(format!("ld.global.u32 {r}, [{addr}];"));
        r
    }

    /// Loads one `u64` value from global memory at `ptr + byte_offset` (`ld.global.u64`).
    pub fn ld_global_u64(&mut self, ptr: Reg64, byte_offset: i32) -> Reg64 {
        let rd = self.alloc_rd();
        let mem = format_ptr_offset(ptr, byte_offset);
        self.emit_raw(format!("ld.global.u64 {rd}, {mem};"));
        rd
    }

    /// Loads one signed 32-bit integer from global memory at `ptr + byte_offset` (`ld.global.s32`).
    pub fn ld_global_s32(&mut self, ptr: Reg64, byte_offset: i32) -> Reg32 {
        let r = self.alloc_r();
        let mem = format_ptr_offset(ptr, byte_offset);
        self.emit_raw(format!("ld.global.s32 {r}, {mem};"));
        r
    }

    /// Loads four 32-bit words (16 bytes) from global memory at `ptr + byte_offset` (`ld.global.v4.b32`).
    pub fn ld_global_v4_b32(&mut self, ptr: Reg64, byte_offset: i32) -> [Reg32; 4] {
        let r0 = self.alloc_r();
        let r1 = self.alloc_r();
        let r2 = self.alloc_r();
        let r3 = self.alloc_r();
        let mem = format_ptr_offset(ptr, byte_offset);
        self.emit_raw(format!(
            "ld.global.v4.b32 {{{r0}, {r1}, {r2}, {r3}}}, {mem};"
        ));
        [r0, r1, r2, r3]
    }

    /// Stores four 32-bit words (16 bytes) to global memory at `ptr + byte_offset` (`st.global.v4.b32`).
    pub fn st_global_v4_b32(&mut self, ptr: Reg64, byte_offset: i32, vals: [Reg32; 4]) {
        let mem = format_ptr_offset(ptr, byte_offset);
        self.emit_raw(format!(
            "st.global.v4.b32 {mem}, {{{}, {}, {}, {}}};",
            vals[0], vals[1], vals[2], vals[3]
        ));
    }

    /// Loads four `f32` values (16 bytes) from global memory at `ptr + byte_offset` (`ld.global.v4.f32`).
    pub fn ld_global_v4_f32(&mut self, ptr: Reg64, byte_offset: i32) -> [RegF32; 4] {
        let f0 = self.alloc_f();
        let f1 = self.alloc_f();
        let f2 = self.alloc_f();
        let f3 = self.alloc_f();
        let mem = format_ptr_offset(ptr, byte_offset);
        self.emit_raw(format!(
            "ld.global.v4.f32 {{{f0}, {f1}, {f2}, {f3}}}, {mem};"
        ));
        [f0, f1, f2, f3]
    }

    /// Stores four `f32` values (16 bytes) to global memory at `ptr + byte_offset` (`st.global.v4.f32`).
    pub fn st_global_v4_f32(&mut self, ptr: Reg64, byte_offset: i32, vals: [RegF32; 4]) {
        let mem = format_ptr_offset(ptr, byte_offset);
        self.emit_raw(format!(
            "st.global.v4.f32 {mem}, {{{}, {}, {}, {}}};",
            vals[0], vals[1], vals[2], vals[3]
        ));
    }

    /// Unpacks a packed `bf16x2` 32-bit register into `(lo, hi)` `f32` registers (`mov.b32` + `cvt.f32.bf16`).
    pub fn unpack_bf16x2_to_f32(&mut self, packed: Reg32) -> (RegF32, RegF32) {
        let h_lo = self.alloc_h();
        let h_hi = self.alloc_h();
        let f_lo = self.alloc_f();
        let f_hi = self.alloc_f();
        self.emit_raw(format!("mov.b32 {{{h_lo}, {h_hi}}}, {packed};"));
        self.emit_raw(format!("cvt.f32.bf16 {f_lo}, {h_lo};"));
        self.emit_raw(format!("cvt.f32.bf16 {f_hi}, {h_hi};"));
        (f_lo, f_hi)
    }

    /// Loads one zero-extended `u8` byte from global memory into a [`Reg32`] (`ld.global.u8`).
    pub fn ld_global_u8_u32(&mut self, addr: Reg64) -> Reg32 {
        let r = self.alloc_r();
        self.emit_raw(format!("ld.global.u8 {r}, [{addr}];"));
        r
    }

    /// Loads one `f32` value from CTA shared memory (`ld.shared.f32`).
    pub fn ld_shared_f32(&mut self, addr: Reg32) -> RegF32 {
        let f = self.alloc_f();
        self.emit_raw(format!("ld.shared.f32 {f}, [{addr}];"));
        f
    }

    /// Stores one `f32` value to CTA shared memory (`st.shared.f32`).
    pub fn st_shared_f32(&mut self, addr: Reg32, val: RegF32) {
        self.emit_raw(format!("st.shared.f32 [{addr}], {val};"));
    }

    /// Loads one `u32` value from CTA shared memory (`ld.shared.u32`).
    pub fn ld_shared_u32(&mut self, addr: Reg32) -> Reg32 {
        let r = self.alloc_r();
        self.emit_inst(
            DslInst::LdSharedU32 {
                dst_r: r,
                addr_r: addr,
            },
            format!("ld.shared.u32 {r}, [{addr}];"),
        );
        r
    }

    /// Stores one `u32` value to CTA shared memory (`st.shared.u32`).
    pub fn st_shared_u32(&mut self, addr: Reg32, val: Reg32) {
        self.emit_inst(
            DslInst::StSharedU32 {
                addr_r: addr,
                val_r: val,
            },
            format!("st.shared.u32 [{addr}], {val};"),
        );
    }

    /// Loads one zero-extended `u8` byte from CTA shared memory into a [`Reg32`] (`ld.shared.u8`).
    pub fn ld_shared_u8_u32(&mut self, addr: Reg32) -> Reg32 {
        let r = self.alloc_r();
        self.emit_raw(format!("ld.shared.u8 {r}, [{addr}];"));
        r
    }

    /// Stores one `f32` value to global memory (`st.global.f32`).
    pub fn st_global_f32(&mut self, addr: Reg64, val: RegF32) {
        self.emit_inst(
            DslInst::StGlobalF32 {
                addr_rd: addr,
                val_f: val,
            },
            format!("st.global.f32 [{addr}], {val};"),
        );
    }

    /// Stores one 32-bit word to global memory (`st.global.b32`).
    pub fn st_global_b32(&mut self, addr: Reg64, val: Reg32) {
        self.emit_raw(format!("st.global.b32 [{addr}], {val};"));
    }

    /// Stores one 32-bit unsigned integer to global memory (`st.global.u32`).
    pub fn st_global_u32(&mut self, addr: Reg64, val: Reg32) {
        self.emit_raw(format!("st.global.u32 [{addr}], {val};"));
    }

    /// Packs two `f32` values into a `bf16x2` 32-bit register with round-to-nearest-even (`cvt.rn.bf16x2.f32`).
    pub fn cvt_rn_bf16x2_f32(&mut self, hi: RegF32, lo: RegF32) -> Reg32 {
        let r = self.alloc_r();
        self.emit_inst(
            DslInst::CvtRnBf16x2F32 {
                dst_r: r,
                hi_f: hi,
                lo_f: lo,
            },
            format!("cvt.rn.bf16x2.f32 {r}, {hi}, {lo};"),
        );
        r
    }

    /// Converts `val` to `bf16` with round-to-nearest-even and stores to global memory (`cvt.rn.bf16.f32` + `st.global.b16`).
    pub fn st_global_f32_as_bf16(&mut self, addr: Reg64, val: RegF32) {
        let h = self.alloc_h();
        self.emit_inst(
            DslInst::StGlobalF32AsBf16 {
                addr_rd: addr,
                tmp_h: h,
                val_f: val,
            },
            format!("cvt.rn.bf16.f32 {h}, {val};"),
        );
        self.emit_ptx(format!("st.global.b16 [{addr}], {h};"));
    }

    /// Packs two `f32` values into `e4m3x2` with finite saturation and stores 2 bytes to global memory (`cvt.rn.satfinite.e4m3x2.f32` + `st.global.b16`).
    pub fn st_global_f32x2_as_e4m3x2(&mut self, addr: Reg64, hi: RegF32, lo: RegF32) {
        let h = self.alloc_h();
        self.emit_raw(format!("cvt.rn.satfinite.e4m3x2.f32 {h}, {hi}, {lo};"));
        self.emit_raw(format!("st.global.b16 [{addr}], {h};"));
    }

    /// Quantizes `(hi, lo)` `f32` values to `e4m3x2` with finite saturation and widens back to `(lo, hi)` `f32` (`cvt.rn.satfinite.e4m3x2.f32` + `cvt.rn.f16x2.e4m3x2` + `mov.b32` + `cvt.f32.f16`).
    pub fn round_e4m3x2_f32(&mut self, hi: RegF32, lo: RegF32) -> (RegF32, RegF32) {
        let h_q = self.alloc_h();
        self.emit_raw(format!("cvt.rn.satfinite.e4m3x2.f32 {h_q}, {hi}, {lo};"));
        self.unpack_e4m3x2_to_f32(h_q)
    }

    /// Loads two packed `e4m3` bytes from global memory and widens them to `(lo, hi)` `f32` (`ld.global.b16` + `cvt.rn.f16x2.e4m3x2` + `mov.b32` + `cvt.f32.f16`).
    pub fn ld_global_e4m3x2_as_f32(&mut self, addr: Reg64) -> (RegF32, RegF32) {
        let h_q = self.alloc_h();
        self.emit_raw(format!("ld.global.b16 {h_q}, [{addr}];"));
        self.unpack_e4m3x2_to_f32(h_q)
    }

    /// Widens four packed `e4m3` bytes to `f32` in increasing byte order, least significant byte first.
    pub fn unpack_e4m3x4_to_f32(&mut self, packed: Reg32) -> [RegF32; 4] {
        let lo = self.alloc_h();
        let hi = self.alloc_h();
        self.emit_raw(format!("mov.b32 {{{lo}, {hi}}}, {packed};"));
        let (a, b) = self.unpack_e4m3x2_to_f32(lo);
        let (c, d) = self.unpack_e4m3x2_to_f32(hi);
        [a, b, c, d]
    }

    fn unpack_e4m3x2_to_f32(&mut self, packed: Reg16) -> (RegF32, RegF32) {
        let r_f16x2 = self.alloc_r();
        let h_lo = self.alloc_h();
        let h_hi = self.alloc_h();
        let f_lo = self.alloc_f();
        let f_hi = self.alloc_f();
        self.emit_raw(format!("cvt.rn.f16x2.e4m3x2 {r_f16x2}, {packed};"));
        self.emit_raw(format!("mov.b32 {{{h_lo}, {h_hi}}}, {r_f16x2};"));
        self.emit_raw(format!("cvt.f32.f16 {f_lo}, {h_lo};"));
        self.emit_raw(format!("cvt.f32.f16 {f_hi}, {h_hi};"));
        (f_lo, f_hi)
    }

    /// Packs two `f32` values into `e4m3x2` with finite saturation (`cvt.rn.satfinite.e4m3x2.f32`) and zero-extends into a 32-bit register (`mov.b32` pair).
    pub fn cvt_rn_satfinite_e4m3x4_f32(
        &mut self,
        v3: RegF32,
        v2: RegF32,
        v1: RegF32,
        v0: RegF32,
    ) -> Reg32 {
        let h_lo = self.alloc_h();
        let h_hi = self.alloc_h();
        let r = self.alloc_r();
        self.emit_raw(format!("cvt.rn.satfinite.e4m3x2.f32 {h_lo}, {v1}, {v0};"));
        self.emit_raw(format!("cvt.rn.satfinite.e4m3x2.f32 {h_hi}, {v3}, {v2};"));
        self.emit_raw(format!("mov.b32 {r}, {{{h_lo}, {h_hi}}};"));
        r
    }

    /// Packs two `f32` values into `e5m2x2` with finite saturation and stores 2 bytes to global memory (`cvt.rn.satfinite.e5m2x2.f32` + `st.global.b16`).
    pub fn st_global_f32x2_as_e5m2x2(&mut self, addr: Reg64, hi: RegF32, lo: RegF32) {
        let h = self.alloc_h();
        self.emit_raw(format!("cvt.rn.satfinite.e5m2x2.f32 {h}, {hi}, {lo};"));
        self.emit_raw(format!("st.global.b16 [{addr}], {h};"));
    }

    /// Loads two packed `e5m2` bytes from global memory and converts them into a packed `f16x2` 32-bit register (`ld.global.b16` + `cvt.rn.f16x2.e5m2x2`).
    pub fn ld_global_e5m2x2_as_f16x2(&mut self, addr: Reg64) -> Reg32 {
        let h = self.alloc_h();
        let r = self.alloc_r();
        self.emit_raw(format!("ld.global.b16 {h}, [{addr}];"));
        self.emit_raw(format!("cvt.rn.f16x2.e5m2x2 {r}, {h};"));
        r
    }

    /// Stores one `m8n8` `b16` matrix from registers to shared memory across the warp (`stmatrix.sync.aligned.m8n8.x1[.trans].shared.b16`).
    pub fn stmatrix_x1_b16(&mut self, smem_addr: Reg32, r0: Reg32, trans: bool) {
        let tr = if trans { ".trans" } else { "" };
        self.emit_raw(format!(
            "stmatrix.sync.aligned.m8n8.x1{tr}.shared.b16 [{smem_addr}], {{{r0}}};"
        ));
    }

    /// Stores two `m8n8` `b16` matrices from registers to shared memory across the warp (`stmatrix.sync.aligned.m8n8.x2[.trans].shared.b16`).
    pub fn stmatrix_x2_b16(&mut self, smem_addr: Reg32, regs: [Reg32; 2], trans: bool) {
        let tr = if trans { ".trans" } else { "" };
        self.emit_inst(
            DslInst::StMatrixX2B16 {
                addr_r: smem_addr,
                vals_r2: regs,
                trans,
            },
            format!(
                "stmatrix.sync.aligned.m8n8.x2{tr}.shared.b16 [{smem_addr}], {{{}, {}}};",
                regs[0], regs[1]
            ),
        );
    }

    /// Stores four `m8n8` `b16` matrices from registers to shared memory across the warp (`stmatrix.sync.aligned.m8n8.x4[.trans].shared.b16`).
    pub fn stmatrix_x4_b16(&mut self, smem_addr: Reg32, regs: [Reg32; 4], trans: bool) {
        let tr = if trans { ".trans" } else { "" };
        self.emit_inst(
            DslInst::StMatrixX4B16 {
                addr_r: smem_addr,
                vals_r4: regs,
                trans,
            },
            format!(
                "stmatrix.sync.aligned.m8n8.x4{tr}.shared.b16 [{smem_addr}], {{{}, {}, {}, {}}};",
                regs[0], regs[1], regs[2], regs[3]
            ),
        );
    }

    /// Encodes a 64-bit Hopper GMMA shared-memory matrix descriptor from CTA shared address `smem_addr`
    /// and `swizzle` (using canonical `lbo_bytes = 16` and `sbo_bytes = 8 * swizzle.row_bytes()`).
    pub fn gmma_smem_desc(&mut self, smem_addr: Reg32, swizzle: SwizzleLayout) -> Reg64 {
        let lbo_bytes = 16u32;
        let sbo_bytes = 8u32 * swizzle.row_bytes();
        let sh = self.shr_u32_imm(smem_addr, 4);
        let lo = self.and_b32_imm(sh, 0x3fff);
        let rd_lo = self.alloc_rd();
        self.emit_inst(
            DslInst::CvtU64U32 {
                dst_rd: rd_lo,
                src_r: lo,
            },
            format!("cvt.u64.u32 {rd_lo}, {lo};"),
        );
        let upper = ((u64::from(lbo_bytes >> 4) & 0x3fff) << 16)
            | ((u64::from(sbo_bytes >> 4) & 0x3fff) << 32)
            | (swizzle.gmma_layout_type() << 62);
        let rd = self.alloc_rd();
        self.emit_inst(
            DslInst::OrB64Imm {
                dst_rd: rd,
                src_rd: rd_lo,
                imm64: upper,
            },
            format!("or.b64 {rd}, {rd_lo}, 0x{upper:016x};"),
        );
        rd
    }

    /// Advances a 64-bit Hopper GMMA shared-memory descriptor by `byte_delta` bytes (`byte_delta >> 4` descriptor units).
    pub fn gmma_desc_add_byte_offset(&mut self, desc: Reg64, byte_delta: u32) -> Reg64 {
        self.add_u64_imm(desc, u64::from(byte_delta >> 4))
    }

    /// Enforces warpgroup register-to-async-MMA ordering (`wgmma.fence.sync.aligned`).
    pub fn wgmma_fence(&mut self) {
        self.emit_inst(DslInst::WgmmaFence, "wgmma.fence.sync.aligned;");
    }

    /// Commits all preceding `wgmma.mma_async` instructions into a FIFO group (`wgmma.commit_group.sync.aligned`).
    pub fn wgmma_commit_group(&mut self) {
        self.emit_inst(
            DslInst::WgmmaCommitGroup,
            "wgmma.commit_group.sync.aligned;",
        );
    }

    /// Waits until at most `max_pending` committed `wgmma` groups remain in flight (`wgmma.wait_group.sync.aligned`).
    pub fn wgmma_wait_group(&mut self, max_pending: u32) {
        self.emit_inst(
            DslInst::WgmmaWaitGroup { max_pending },
            format!("wgmma.wait_group.sync.aligned {max_pending};"),
        );
    }

    fn format_wgmma_f32_tuple(d: &[RegF32]) -> Result<(u32, String), &'static str> {
        let n_usize = d
            .len()
            .checked_mul(2)
            .ok_or("wgmma f32 accumulator slice length overflows N")?;
        let n = u32::try_from(n_usize)
            .map_err(|_| "wgmma N dimension must be a multiple of 8 in 8..=256")?;
        if !(8..=256).contains(&n) || !n.is_multiple_of(8) {
            return Err(
                "wgmma f32 accumulator slice length must equal N / 2 with N a multiple of 8 in 8..=256",
            );
        }
        let d_list = d
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        Ok((n, d_list))
    }

    /// Issues Hopper SS `wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16` with shared A and B descriptors (`n = d.len() * 2`).
    pub fn wgmma_ss_bf16_f32(
        &mut self,
        d: &[RegF32],
        a_desc: Reg64,
        b_desc: Reg64,
        scale_d: bool,
    ) -> Result<(), &'static str> {
        self.wgmma_ss_bf16_f32_trans(d, a_desc, b_desc, scale_d, false, false)
    }

    /// Issues Hopper SS `wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16` with explicit A/B transpose flags (`n = d.len() * 2`).
    pub fn wgmma_ss_bf16_f32_trans(
        &mut self,
        d: &[RegF32],
        a_desc: Reg64,
        b_desc: Reg64,
        scale_d: bool,
        trans_a: bool,
        trans_b: bool,
    ) -> Result<(), &'static str> {
        let (n, d_list) = Self::format_wgmma_f32_tuple(d)?;
        let sd = u32::from(scale_d);
        let ta = u32::from(trans_a);
        let tb = u32::from(trans_b);
        let inst = DslInst::WgmmaMmaAsyncSsBf16 {
            d_regs: d.to_vec(),
            desc_a: a_desc,
            desc_b: b_desc,
            n_dim: n,
            scale_d,
            trans_a,
            trans_b,
        };
        self.emit_inst(inst, format!(
            "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{d_list}}}, {a_desc}, {b_desc}, {sd}, 1, 1, {ta}, {tb};"
        ));
        Ok(())
    }

    fn emit_wgmma_rs_bf16(
        &mut self,
        d: &[RegF32],
        a_r4: [Reg32; 4],
        desc_b: Reg64,
        scale_d: bool,
        trans_b: bool,
    ) -> Result<(), &'static str> {
        let (n_dim, d_list) = Self::format_wgmma_f32_tuple(d)?;
        let sd = u32::from(scale_d);
        let tb = u32::from(trans_b);
        let inst = DslInst::WgmmaMmaAsyncRsBf16 {
            d_regs: d.to_vec(),
            a_r4,
            desc_b,
            n_dim,
            scale_d,
            trans_b,
        };
        self.emit_inst(inst, format!(
            "wgmma.mma_async.sync.aligned.m64n{n_dim}k16.f32.bf16.bf16 {{{d_list}}}, {{{}, {}, {}, {}}}, {desc_b}, {sd}, 1, 1, {tb};",
            a_r4[0], a_r4[1], a_r4[2], a_r4[3]
        ));
        Ok(())
    }

    /// Issues Hopper RS `wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16` with register A fragment and K-major shared B descriptor (`n = d.len() * 2`).
    pub fn wgmma_rs_bf16_f32(
        &mut self,
        d: &[RegF32],
        a_regs: [Reg32; 4],
        b_desc: Reg64,
        scale_d: bool,
    ) -> Result<(), &'static str> {
        self.emit_wgmma_rs_bf16(d, a_regs, b_desc, scale_d, false)
    }

    /// Issues Hopper RS `wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16` with register A fragment and transposed (MN-major) shared B descriptor (`n = d.len() * 2`).
    pub fn wgmma_rs_bf16_f32_trans_b(
        &mut self,
        d: &[RegF32],
        a_regs: [Reg32; 4],
        b_desc: Reg64,
        scale_d: bool,
    ) -> Result<(), &'static str> {
        self.emit_wgmma_rs_bf16(d, a_regs, b_desc, scale_d, true)
    }

    /// Issues Hopper SS `wgmma.mma_async.sync.aligned.m64n{n}k16.f32.f16.f16` with shared A and B descriptors (`n = d.len() * 2`).
    pub fn wgmma_ss_f16_f32(
        &mut self,
        d: &[RegF32],
        a_desc: Reg64,
        b_desc: Reg64,
        scale_d: bool,
    ) -> Result<(), &'static str> {
        self.wgmma_ss_f16_f32_trans(d, a_desc, b_desc, scale_d, false, false)
    }

    /// Issues Hopper SS `wgmma.mma_async.sync.aligned.m64n{n}k16.f32.f16.f16` with explicit A/B transpose flags (`n = d.len() * 2`).
    pub fn wgmma_ss_f16_f32_trans(
        &mut self,
        d: &[RegF32],
        a_desc: Reg64,
        b_desc: Reg64,
        scale_d: bool,
        trans_a: bool,
        trans_b: bool,
    ) -> Result<(), &'static str> {
        let (n, d_list) = Self::format_wgmma_f32_tuple(d)?;
        let sd = u32::from(scale_d);
        let ta = u32::from(trans_a);
        let tb = u32::from(trans_b);
        self.emit_raw(format!(
            "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.f16.f16 {{{d_list}}}, {a_desc}, {b_desc}, {sd}, 1, 1, {ta}, {tb};"
        ));
        Ok(())
    }

    /// Issues Hopper RS `wgmma.mma_async.sync.aligned.m64n{n}k16.f32.f16.f16` with register A fragment and K-major shared B descriptor (`n = d.len() * 2`).
    pub fn wgmma_rs_f16_f32(
        &mut self,
        d: &[RegF32],
        a_regs: [Reg32; 4],
        b_desc: Reg64,
        scale_d: bool,
    ) -> Result<(), &'static str> {
        let (n, d_list) = Self::format_wgmma_f32_tuple(d)?;
        let sd = u32::from(scale_d);
        self.emit_raw(format!(
            "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.f16.f16 {{{d_list}}}, {{{}, {}, {}, {}}}, {b_desc}, {sd}, 1, 1, 0;",
            a_regs[0], a_regs[1], a_regs[2], a_regs[3]
        ));
        Ok(())
    }

    /// Issues Hopper RS `wgmma.mma_async.sync.aligned.m64n{n}k16.f32.f16.f16` with register A fragment and transposed (MN-major) shared B descriptor (`n = d.len() * 2`).
    pub fn wgmma_rs_f16_f32_trans_b(
        &mut self,
        d: &[RegF32],
        a_regs: [Reg32; 4],
        b_desc: Reg64,
        scale_d: bool,
    ) -> Result<(), &'static str> {
        let (n, d_list) = Self::format_wgmma_f32_tuple(d)?;
        let sd = u32::from(scale_d);
        self.emit_raw(format!(
            "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.f16.f16 {{{d_list}}}, {{{}, {}, {}, {}}}, {b_desc}, {sd}, 1, 1, 1;",
            a_regs[0], a_regs[1], a_regs[2], a_regs[3]
        ));
        Ok(())
    }

    /// Issues Hopper SS FP8 `wgmma.mma_async.sync.aligned.m64n{n}k32.f32.{e4m3|e5m2}.{e4m3|e5m2}` with shared A and B descriptors (`n = d.len() * 2`).
    pub fn wgmma_ss_fp8_f32(
        &mut self,
        d: &[RegF32],
        a_desc: Reg64,
        b_desc: Reg64,
        a_is_e5m2: bool,
        b_is_e5m2: bool,
        scale_d: bool,
    ) -> Result<(), &'static str> {
        let (n, d_list) = Self::format_wgmma_f32_tuple(d)?;
        let a_ty = if a_is_e5m2 { "e5m2" } else { "e4m3" };
        let b_ty = if b_is_e5m2 { "e5m2" } else { "e4m3" };
        let sd = u32::from(scale_d);
        self.emit_raw(format!(
            "wgmma.mma_async.sync.aligned.m64n{n}k32.f32.{a_ty}.{b_ty} {{{d_list}}}, {a_desc}, {b_desc}, {sd}, 1, 1;"
        ));
        Ok(())
    }

    /// Issues Hopper RS FP8 `wgmma.mma_async.sync.aligned.m64n{n}k32.f32.{e4m3|e5m2}.{e4m3|e5m2}` with register A fragment and shared B descriptor (`n = d.len() * 2`).
    pub fn wgmma_rs_fp8_f32(
        &mut self,
        d: &[RegF32],
        a_regs: [Reg32; 4],
        b_desc: Reg64,
        a_is_e5m2: bool,
        b_is_e5m2: bool,
        scale_d: bool,
    ) -> Result<(), &'static str> {
        let (n, d_list) = Self::format_wgmma_f32_tuple(d)?;
        let a_ty = if a_is_e5m2 { "e5m2" } else { "e4m3" };
        let b_ty = if b_is_e5m2 { "e5m2" } else { "e4m3" };
        let sd = u32::from(scale_d);
        self.emit_raw(format!(
            "wgmma.mma_async.sync.aligned.m64n{n}k32.f32.{a_ty}.{b_ty} {{{d_list}}}, {{{}, {}, {}, {}}}, {b_desc}, {sd}, 1, 1;",
            a_regs[0], a_regs[1], a_regs[2], a_regs[3]
        ));
        Ok(())
    }

    fn ld_matrix_x2(&mut self, addr_r: Reg32, trans: bool) -> [Reg32; 2] {
        let dst_r2 = std::array::from_fn(|_| self.alloc_r());
        let [r0, r1] = dst_r2;
        let tr = if trans { ".trans" } else { "" };
        let inst = DslInst::LdMatrixX2B16 {
            dst_r2,
            addr_r,
            trans,
        };
        self.emit_inst(
            inst,
            format!("ldmatrix.sync.aligned.m8n8.x2{tr}.shared.b16 {{{r0}, {r1}}}, [{addr_r}];"),
        );
        dst_r2
    }

    /// Loads two `m8n8` `b16` matrices from shared memory across the warp (`ldmatrix.sync.aligned.m8n8.x2.shared.b16`).
    pub fn ldmatrix_x2_b16(&mut self, smem_addr: Reg32) -> [Reg32; 2] {
        self.ld_matrix_x2(smem_addr, false)
    }

    /// Loads two transposed `m8n8` `b16` matrices from shared memory across the warp (`ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16`).
    pub fn ldmatrix_x2_trans_b16(&mut self, smem_addr: Reg32) -> [Reg32; 2] {
        self.ld_matrix_x2(smem_addr, true)
    }

    fn ld_matrix_x4(&mut self, addr_r: Reg32, trans: bool) -> [Reg32; 4] {
        let dst_r4 = std::array::from_fn(|_| self.alloc_r());
        let [r0, r1, r2, r3] = dst_r4;
        let tr = if trans { ".trans" } else { "" };
        let inst = DslInst::LdMatrixX4B16 {
            dst_r4,
            addr_r,
            trans,
        };
        self.emit_inst(inst, format!("ldmatrix.sync.aligned.m8n8.x4{tr}.shared.b16 {{{r0}, {r1}, {r2}, {r3}}}, [{addr_r}];"));
        dst_r4
    }

    /// Loads four `m8n8` `b16` matrices from shared memory across the warp (`ldmatrix.sync.aligned.m8n8.x4.shared.b16`).
    pub fn ldmatrix_x4_b16(&mut self, smem_addr: Reg32) -> [Reg32; 4] {
        self.ld_matrix_x4(smem_addr, false)
    }

    /// Loads four transposed `m8n8` `b16` matrices from shared memory across the warp (`ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16`).
    pub fn ldmatrix_x4_trans_b16(&mut self, smem_addr: Reg32) -> [Reg32; 4] {
        self.ld_matrix_x4(smem_addr, true)
    }

    /// Issues a 16-byte cache-global async copy with dynamic `src_size` zero-fill (`cp.async.cg.shared.global`).
    pub fn cp_async_16b_zfill(&mut self, smem_addr: Reg32, global_addr: Reg64, src_size: Reg32) {
        self.emit_raw(format!(
            "cp.async.cg.shared.global [{smem_addr}], [{global_addr}], 16, {src_size};"
        ));
    }

    // --- Commutative atomics & reductions ---

    /// Performs a relaxed scoped global `f32` atomic add and returns the previous value (`atom.<scope>.global.add.f32`).
    pub fn atom_add_global_f32(&mut self, scope: AtomicScope, addr: Reg64, val: RegF32) -> RegF32 {
        let dst = self.alloc_f();
        let sp = scope.ptx_suffix();
        self.emit_raw(format!("atom{sp}.global.add.f32 {dst}, [{addr}], {val};"));
        dst
    }

    /// Performs a relaxed scoped global `u32` atomic add and returns the previous value (`atom.<scope>.global.add.u32`).
    pub fn atom_add_global_u32(&mut self, scope: AtomicScope, addr: Reg64, val: Reg32) -> Reg32 {
        let dst = self.alloc_r();
        let sp = scope.ptx_suffix();
        self.emit_raw(format!("atom{sp}.global.add.u32 {dst}, [{addr}], {val};"));
        dst
    }

    /// Performs a relaxed scoped global `f32` reduction add without returning a value (`red.<scope>.global.add.f32`).
    pub fn red_add_global_f32(&mut self, scope: AtomicScope, addr: Reg64, val: RegF32) {
        let sp = scope.ptx_suffix();
        self.emit_raw(format!("red{sp}.global.add.f32 [{addr}], {val};"));
    }

    /// Performs a relaxed scoped global `u32` reduction add without returning a value (`red.<scope>.global.add.u32`).
    pub fn red_add_global_u32(&mut self, scope: AtomicScope, addr: Reg64, val: Reg32) {
        let sp = scope.ptx_suffix();
        self.emit_raw(format!("red{sp}.global.add.u32 [{addr}], {val};"));
    }

    /// Performs a CTA shared-memory `f32` atomic add and returns the previous value (`atom.shared.add.f32`).
    pub fn atom_add_shared_f32(&mut self, addr: Reg32, val: RegF32) -> RegF32 {
        let dst = self.alloc_f();
        self.emit_raw(format!("atom.shared.add.f32 {dst}, [{addr}], {val};"));
        dst
    }

    /// Performs a CTA shared-memory `u32` atomic add and returns the previous value (`atom.shared.add.u32`).
    pub fn atom_add_shared_u32(&mut self, addr: Reg32, val: Reg32) -> Reg32 {
        let dst = self.alloc_r();
        self.emit_raw(format!("atom.shared.add.u32 {dst}, [{addr}], {val};"));
        dst
    }

    // --- Floating-point math ---

    /// Materializes a bit-exact `f32` immediate (`mov.f32 %f, 0f...`).
    pub fn const_f32(&mut self, val: f32) -> RegF32 {
        let f = self.alloc_f();
        let bits = val.to_bits();
        self.emit_inst(
            DslInst::MovF32 {
                dst_f: f,
                src_f32: F32Operand::Bits(bits),
            },
            format!("mov.f32 {f}, 0f{bits:08x};"),
        );
        f
    }

    /// Overwrites an existing `f32` register `dst` with `src` (`mov.f32`).
    pub fn assign_f32(&mut self, dst: RegF32, src: RegF32) {
        self.emit_inst(
            DslInst::MovF32 {
                dst_f: dst,
                src_f32: F32Operand::Reg(src),
            },
            format!("mov.f32 {dst}, {src};"),
        );
    }

    /// Adds two `f32` registers (`add.f32`).
    pub fn add_f32(&mut self, a: RegF32, b: RegF32) -> RegF32 {
        let f = self.alloc_f();
        self.add_f32_into(f, a, b);
        f
    }

    /// Adds a bit-exact `f32` immediate to `a` (`add.f32`).
    pub fn add_f32_imm(&mut self, a: RegF32, c: f32) -> RegF32 {
        let f = self.alloc_f();
        let bits = c.to_bits();
        self.emit_inst(
            DslInst::AddF32 {
                dst_f: f,
                lhs_f: a,
                rhs_f32: F32Operand::Bits(bits),
            },
            format!("add.f32 {f}, {a}, 0f{bits:08x};"),
        );
        f
    }

    /// Adds `a` and `b` in place into `dst` (`add.f32`).
    pub fn add_f32_into(&mut self, dst: RegF32, a: RegF32, b: RegF32) {
        self.emit_inst(
            DslInst::AddF32 {
                dst_f: dst,
                lhs_f: a,
                rhs_f32: F32Operand::Reg(b),
            },
            format!("add.f32 {dst}, {a}, {b};"),
        );
    }

    /// Subtracts `b` from `a` (`sub.f32`).
    pub fn sub_f32(&mut self, a: RegF32, b: RegF32) -> RegF32 {
        let f = self.alloc_f();
        self.emit_inst(
            DslInst::SubF32 {
                dst_f: f,
                lhs_f: a,
                rhs_f: b,
            },
            format!("sub.f32 {f}, {a}, {b};"),
        );
        f
    }

    /// Multiplies two `f32` registers (`mul.f32`).
    pub fn mul_f32(&mut self, a: RegF32, b: RegF32) -> RegF32 {
        let f = self.alloc_f();
        self.mul_f32_into(f, a, b);
        f
    }

    /// Multiplies `a` and `b` in place into `dst` (`mul.f32`).
    pub fn mul_f32_into(&mut self, dst: RegF32, a: RegF32, b: RegF32) {
        self.emit_inst(
            DslInst::MulF32 {
                dst_f: dst,
                lhs_f: a,
                rhs_f32: F32Operand::Reg(b),
            },
            format!("mul.f32 {dst}, {a}, {b};"),
        );
    }

    /// Multiplies `a` by a bit-exact `f32` immediate (`mul.f32`).
    pub fn mul_f32_imm(&mut self, a: RegF32, c: f32) -> RegF32 {
        let f = self.alloc_f();
        let bits = c.to_bits();
        self.emit_inst(
            DslInst::MulF32 {
                dst_f: f,
                lhs_f: a,
                rhs_f32: F32Operand::Bits(bits),
            },
            format!("mul.f32 {f}, {a}, 0f{bits:08x};"),
        );
        f
    }

    /// Computes fused multiply-add `a * b + c` with round-to-nearest-even (`fma.rn.f32`).
    pub fn fma_f32(&mut self, a: RegF32, b: RegF32, c: RegF32) -> RegF32 {
        let f = self.alloc_f();
        self.fma_f32_into(f, a, b, c);
        f
    }

    /// Computes fused multiply-add `dst = a * b + c` in place (`fma.rn.f32`).
    pub fn fma_f32_into(&mut self, dst: RegF32, a: RegF32, b: RegF32, c: RegF32) {
        self.emit_inst(
            DslInst::FmaRnF32 {
                dst_f: dst,
                a_f: a,
                b_f: b,
                c_f: c,
            },
            format!("fma.rn.f32 {dst}, {a}, {b}, {c};"),
        );
    }

    /// Computes fused multiply-add `a * b + c` with round-toward-negative-infinity (`fma.rm.f32`).
    pub fn fma_rm_f32(&mut self, a: RegF32, b: RegF32, c: RegF32) -> RegF32 {
        let f = self.alloc_f();
        self.emit_raw(format!("fma.rm.f32 {f}, {a}, {b}, {c};"));
        f
    }

    /// Clamps an `f32` value to `[0.0, 1.0]` (`cvt.sat.f32.f32`).
    pub fn cvt_sat_f32(&mut self, a: RegF32) -> RegF32 {
        let f = self.alloc_f();
        self.emit_raw(format!("cvt.sat.f32.f32 {f}, {a};"));
        f
    }

    /// Reinterprets the 32 IEEE-754 bits of an `f32` register as a `u32` register (`mov.b32`).
    pub fn f32_to_bits_u32(&mut self, a: RegF32) -> Reg32 {
        let r = self.alloc_r();
        self.emit_raw(format!("mov.b32 {r}, {a};"));
        r
    }

    /// Reinterprets a 32-bit `u32` bit pattern as an `f32` register (`mov.b32`).
    pub fn bits_u32_to_f32(&mut self, a: Reg32) -> RegF32 {
        let f = self.alloc_f();
        self.emit_raw(format!("mov.b32 {f}, {a};"));
        f
    }

    /// Computes IEEE `f32` absolute value (`abs.f32`).
    pub fn abs_f32(&mut self, a: RegF32) -> RegF32 {
        let f = self.alloc_f();
        self.emit_raw(format!("abs.f32 {f}, {a};"));
        f
    }

    /// Computes IEEE `f32` negation (`neg.f32`).
    pub fn neg_f32(&mut self, a: RegF32) -> RegF32 {
        let f = self.alloc_f();
        self.emit_raw(format!("neg.f32 {f}, {a};"));
        f
    }

    /// Computes IEEE `f32` minimum of `a` and `b` (`min.f32`).
    pub fn min_f32(&mut self, a: RegF32, b: RegF32) -> RegF32 {
        let f = self.alloc_f();
        self.emit_inst(
            DslInst::MinF32 {
                dst_f: f,
                lhs_f: a,
                rhs_f: b,
            },
            format!("min.f32 {f}, {a}, {b};"),
        );
        f
    }

    /// Computes IEEE `f32` maximum of `a` and `b` (`max.f32`).
    pub fn max_f32(&mut self, a: RegF32, b: RegF32) -> RegF32 {
        let f = self.alloc_f();
        self.emit_inst(
            DslInst::MaxF32 {
                dst_f: f,
                lhs_f: a,
                rhs_f: b,
            },
            format!("max.f32 {f}, {a}, {b};"),
        );
        f
    }

    /// Divides `a` by `b` with round-to-nearest-even (`div.rn.f32`).
    pub fn div_rn_f32(&mut self, a: RegF32, b: RegF32) -> RegF32 {
        let f = self.alloc_f();
        self.emit_raw(format!("div.rn.f32 {f}, {a}, {b};"));
        f
    }

    /// Computes IEEE round-to-nearest-even reciprocal `1 / a` (`rcp.rn.f32`).
    pub fn rcp_rn_f32(&mut self, a: RegF32) -> RegF32 {
        let f = self.alloc_f();
        self.emit_raw(format!("rcp.rn.f32 {f}, {a};"));
        f
    }

    /// Computes IEEE round-to-nearest-even square root (`sqrt.rn.f32`).
    pub fn sqrt_rn_f32(&mut self, a: RegF32) -> RegF32 {
        let f = self.alloc_f();
        self.emit_raw(format!("sqrt.rn.f32 {f}, {a};"));
        f
    }

    /// Converts signed 32-bit integer `a` to `f32` with round-to-nearest-even (`cvt.rn.f32.s32`).
    pub fn cvt_rn_f32_s32(&mut self, a: Reg32) -> RegF32 {
        let f = self.alloc_f();
        self.emit_raw(format!("cvt.rn.f32.s32 {f}, {a};"));
        f
    }

    /// Converts unsigned 32-bit integer `a` to `f32` with round-to-nearest-even (`cvt.rn.f32.u32`).
    pub fn cvt_rn_f32_u32(&mut self, a: Reg32) -> RegF32 {
        let f = self.alloc_f();
        self.emit_raw(format!("cvt.rn.f32.u32 {f}, {a};"));
        f
    }

    /// Converts `f32` to signed 32-bit integer with round-to-nearest-even (`cvt.rni.s32.f32`).
    pub fn cvt_rni_s32_f32(&mut self, a: RegF32) -> Reg32 {
        let r = self.alloc_r();
        self.emit_raw(format!("cvt.rni.s32.f32 {r}, {a};"));
        r
    }

    /// Computes hardware approximate reciprocal square root (`rsqrt.approx.f32`).
    pub fn rsqrt_approx_f32(&mut self, a: RegF32) -> RegF32 {
        let f = self.alloc_f();
        self.emit_raw(format!("rsqrt.approx.f32 {f}, {a};"));
        f
    }

    /// Computes hardware approximate base-2 exponential (`ex2.approx.f32`).
    pub fn ex2_approx_f32(&mut self, a: RegF32) -> RegF32 {
        let f = self.alloc_f();
        self.emit_inst(
            DslInst::Ex2ApproxF32 {
                dst_f: f,
                src_f: a,
                ftz: false,
            },
            format!("ex2.approx.f32 {f}, {a};"),
        );
        f
    }

    /// Computes hardware approximate flush-to-zero base-2 exponential (`ex2.approx.ftz.f32`).
    pub fn ex2_approx_ftz_f32(&mut self, a: RegF32) -> RegF32 {
        let f = self.alloc_f();
        self.emit_inst(
            DslInst::Ex2ApproxF32 {
                dst_f: f,
                src_f: a,
                ftz: true,
            },
            format!("ex2.approx.ftz.f32 {f}, {a};"),
        );
        f
    }

    /// Computes hardware approximate base-2 logarithm (`lg2.approx.f32`).
    pub fn lg2_approx_f32(&mut self, a: RegF32) -> RegF32 {
        let f = self.alloc_f();
        self.emit_raw(format!("lg2.approx.f32 {f}, {a};"));
        f
    }

    /// Computes hardware approximate flush-to-zero base-2 logarithm (`lg2.approx.ftz.f32`).
    pub fn lg2_approx_ftz_f32(&mut self, a: RegF32) -> RegF32 {
        let f = self.alloc_f();
        self.emit_raw(format!("lg2.approx.ftz.f32 {f}, {a};"));
        f
    }

    /// Computes hardware approximate sine (`sin.approx.f32`).
    pub fn sin_approx_f32(&mut self, a: RegF32) -> RegF32 {
        let f = self.alloc_f();
        self.emit_raw(format!("sin.approx.f32 {f}, {a};"));
        f
    }

    /// Computes hardware approximate flush-to-zero sine (`sin.approx.ftz.f32`).
    pub fn sin_approx_ftz_f32(&mut self, a: RegF32) -> RegF32 {
        let f = self.alloc_f();
        self.emit_raw(format!("sin.approx.ftz.f32 {f}, {a};"));
        f
    }

    /// Computes hardware approximate cosine (`cos.approx.f32`).
    pub fn cos_approx_f32(&mut self, a: RegF32) -> RegF32 {
        let f = self.alloc_f();
        self.emit_raw(format!("cos.approx.f32 {f}, {a};"));
        f
    }

    /// Computes hardware approximate flush-to-zero cosine (`cos.approx.ftz.f32`).
    pub fn cos_approx_ftz_f32(&mut self, a: RegF32) -> RegF32 {
        let f = self.alloc_f();
        self.emit_raw(format!("cos.approx.ftz.f32 {f}, {a};"));
        f
    }

    /// Computes hardware approximate flush-to-zero reciprocal (`rcp.approx.ftz.f32`).
    pub fn rcp_approx_ftz_f32(&mut self, a: RegF32) -> RegF32 {
        let f = self.alloc_f();
        self.emit_inst(
            DslInst::RcpApproxFtzF32 { dst_f: f, src_f: a },
            format!("rcp.approx.ftz.f32 {f}, {a};"),
        );
        f
    }

    fn shfl_bfly_f32_into(&mut self, dst_f: RegF32, src_f: RegF32, offset: u32) {
        self.emit_inst(
            DslInst::ShflSyncBflyF32 {
                dst_f,
                src_f,
                offset,
                clamp: 31,
                membermask: u32::MAX,
            },
            format!("shfl.sync.bfly.b32 {dst_f}, {src_f}, {offset}, 31, 0xffffffff;"),
        );
    }

    /// Exchanges one `f32` value with the warp lane at XOR distance `offset` (`shfl.sync.bfly.b32`).
    pub fn shfl_bfly_f32(&mut self, val: RegF32, offset: u32) -> RegF32 {
        let peer = self.alloc_f();
        self.shfl_bfly_f32_into(peer, val, offset);
        peer
    }

    /// Exchanges one `u32` value with the warp lane at XOR distance `offset` (`shfl.sync.bfly.b32`).
    pub fn shfl_bfly_u32(&mut self, val: Reg32, offset: u32) -> Reg32 {
        let peer = self.alloc_r();
        self.emit_raw(format!(
            "shfl.sync.bfly.b32 {peer}, {val}, {offset}, 31, 0xffffffff;"
        ));
        peer
    }

    /// Shifts one `f32` value down by `offset` lanes within the full warp (`shfl.sync.down.b32`).
    pub fn shfl_down_f32(&mut self, val: RegF32, offset: u32) -> RegF32 {
        let peer = self.alloc_f();
        self.emit_raw(format!(
            "shfl.sync.down.b32 {peer}, {val}, {offset}, 31, 0xffffffff;"
        ));
        peer
    }

    /// Shifts one `u32` value down by `offset` lanes within the full warp (`shfl.sync.down.b32`).
    pub fn shfl_down_u32(&mut self, val: Reg32, offset: u32) -> Reg32 {
        let peer = self.alloc_r();
        self.emit_raw(format!(
            "shfl.sync.down.b32 {peer}, {val}, {offset}, 31, 0xffffffff;"
        ));
        peer
    }

    /// Broadcasts one `f32` value from `src_lane` across the full warp (`shfl.sync.idx.b32`).
    pub fn shfl_idx_f32(&mut self, val: RegF32, src_lane: u32) -> RegF32 {
        let peer = self.alloc_f();
        self.emit_raw(format!(
            "shfl.sync.idx.b32 {peer}, {val}, {src_lane}, 31, 0xffffffff;"
        ));
        peer
    }

    /// Broadcasts one `u32` value from `src_lane` across the full warp (`shfl.sync.idx.b32`).
    pub fn shfl_idx_u32(&mut self, val: Reg32, src_lane: u32) -> Reg32 {
        let peer = self.alloc_r();
        self.emit_raw(format!(
            "shfl.sync.idx.b32 {peer}, {val}, {src_lane}, 31, 0xffffffff;"
        ));
        peer
    }

    // --- Warp collectives, pipeline & PDL synchronization ---

    /// Full-warp (`0xffffffff`) 5-step butterfly sum reduction across all 32 lanes.
    pub fn warp_reduce_sum_f32(&mut self, mut val: RegF32) -> RegF32 {
        let peer = self.alloc_f();
        for offset in [16u32, 8, 4, 2, 1] {
            self.shfl_bfly_f32_into(peer, val, offset);
            val = self.add_f32(val, peer);
        }
        val
    }

    /// Commits all prior `cp.async` transfers into a completion group (`cp.async.commit_group`).
    pub fn cp_async_commit_group(&mut self) {
        self.emit_raw("cp.async.commit_group;");
    }

    /// Waits until at most `pending` committed `cp.async` groups remain in flight (`cp.async.wait_group`).
    pub fn cp_async_wait_group(&mut self, pending: u32) {
        self.emit_raw(format!("cp.async.wait_group {pending};"));
    }

    /// Issues `fence.proxy.async.shared::cta;` to make prior generic shared-memory writes visible
    /// to subsequent `cp.async.bulk` / `cp.async.bulk.tensor` shared-to-global transfers.
    pub fn fence_proxy_async_shared_cta(&mut self) {
        self.emit_inst(
            DslInst::FenceProxyAsyncSharedCta,
            "fence.proxy.async.shared::cta;",
        );
    }

    /// Issues `fence.mbarrier_init.release.cluster;` to publish preceding `mbarrier.init` calls.
    pub fn fence_mbarrier_init_release_cluster(&mut self) {
        self.emit_inst(
            DslInst::FenceMbarrierInitReleaseCluster,
            "fence.mbarrier_init.release.cluster;",
        );
    }

    /// Issues `fence.proxy.alias;` to order aliased multicast (`multimem`) and unicast generic proxies.
    pub fn fence_proxy_alias(&mut self) {
        self.emit_raw("fence.proxy.alias;");
    }

    /// Performs a release-ordered scoped global `u32` store (`st.release.<scope>.global.u32`).
    pub fn st_release_global_u32(&mut self, scope: AtomicScope, addr: Reg64, val: Reg32) {
        let sc = scope.scope_name();
        self.emit_raw(format!("st.release.{sc}.global.u32 [{addr}], {val};"));
    }

    /// Emits a wraparound-safe modular `ld.acquire.<scope>.global.u32` spin-wait until `(*addr - target) >= 0` in signed 32-bit arithmetic.
    pub fn spin_acquire_u32_at_least(&mut self, scope: AtomicScope, addr: Reg64, target: Reg32) {
        let sc = scope.scope_name();
        let lbl = self.fresh_label("SPIN");
        let cur = self.alloc_r();
        let diff = self.alloc_r();
        let pred = self.alloc_p();
        self.emit_label(&lbl);
        self.emit_raw(format!("ld.acquire.{sc}.global.u32 {cur}, [{addr}];"));
        self.emit_raw(format!("sub.u32 {diff}, {cur}, {target};"));
        self.emit_raw(format!("setp.lt.s32 {pred}, {diff}, 0;"));
        self.emit_raw(format!("@{pred} bra {lbl};"));
    }

    /// Performs a Hopper `sm_90a` NVSwitch release-ordered multicast `u32` add reduction (`multimem.red.release.<scope>.global.add.u32`).
    pub fn multimem_red_release_add_u32(&mut self, scope: AtomicScope, addr: Reg64, val: u32) {
        let sc = scope.scope_name();
        self.emit_raw(format!(
            "multimem.red.release.{sc}.global.add.u32 [{addr}], {val};"
        ));
    }

    /// Performs a Hopper `sm_90a` NVSwitch multicast 128-bit `f32` sum load-reduce (`multimem.ld_reduce.relaxed.<scope>.global.add.v4.f32`).
    pub fn multimem_ld_reduce_add_v4_f32(
        &mut self,
        scope: AtomicScope,
        addr: Reg64,
    ) -> [RegF32; 4] {
        let sc = scope.scope_name();
        let f0 = self.alloc_f();
        let f1 = self.alloc_f();
        let f2 = self.alloc_f();
        let f3 = self.alloc_f();
        self.emit_raw(format!(
            "multimem.ld_reduce.relaxed.{sc}.global.add.v4.f32 {{{f0}, {f1}, {f2}, {f3}}}, [{addr}];"
        ));
        [f0, f1, f2, f3]
    }

    /// Performs a Hopper `sm_90a` NVSwitch multicast 128-bit `bf16x2` FP32-accumulated sum load-reduce (`multimem.ld_reduce.relaxed.<scope>.global.add.acc::f32.v4.bf16x2`).
    pub fn multimem_ld_reduce_add_v4_bf16x2_acc_f32(
        &mut self,
        scope: AtomicScope,
        addr: Reg64,
    ) -> [Reg32; 4] {
        let sc = scope.scope_name();
        let r0 = self.alloc_r();
        let r1 = self.alloc_r();
        let r2 = self.alloc_r();
        let r3 = self.alloc_r();
        self.emit_raw(format!(
            "multimem.ld_reduce.relaxed.{sc}.global.add.acc::f32.v4.bf16x2 {{{r0}, {r1}, {r2}, {r3}}}, [{addr}];"
        ));
        [r0, r1, r2, r3]
    }

    /// Performs a Hopper `sm_90a` NVSwitch multicast 128-bit `bf16x2` vector store (`multimem.st.relaxed.<scope>.global.v4.bf16x2`).
    pub fn multimem_st_v4_bf16x2(&mut self, scope: AtomicScope, addr: Reg64, vals: [Reg32; 4]) {
        let sc = scope.scope_name();
        self.emit_raw(format!(
            "multimem.st.relaxed.{sc}.global.v4.bf16x2 [{addr}], {{{}, {}, {}, {}}};",
            vals[0], vals[1], vals[2], vals[3]
        ));
    }

    /// Commits all prior `bulk_group` TMA S2G transfers into one FIFO completion group.
    pub fn cp_async_bulk_commit_group(&mut self) {
        self.emit_inst(DslInst::BulkCommitGroup, "cp.async.bulk.commit_group;");
    }

    /// Waits until at most `max_pending` committed `bulk_group` TMA S2G transfers remain in flight.
    pub fn cp_async_bulk_wait_group(&mut self, max_pending: u32) {
        self.emit_inst(
            DslInst::BulkWaitGroup {
                max_pending,
                read_only: false,
            },
            format!("cp.async.bulk.wait_group {max_pending};"),
        );
    }

    /// Waits until shared-memory reads for all but `max_pending` committed `bulk_group` S2G
    /// transfers have completed, allowing safe shared-memory reuse.
    pub fn cp_async_bulk_wait_group_read(&mut self, max_pending: u32) {
        self.emit_inst(
            DslInst::BulkWaitGroup {
                max_pending,
                read_only: true,
            },
            format!("cp.async.bulk.wait_group.read {max_pending};"),
        );
    }

    /// Waits for prior Programmatic Dependent Launch grid dependencies (`griddepcontrol.wait`).
    pub fn pdl_wait(&mut self) {
        self.emit_raw("griddepcontrol.wait;");
    }

    /// Signals dependent grids to launch under Programmatic Dependent Launch (`griddepcontrol.launch_dependents`).
    pub fn pdl_launch_dependents(&mut self) {
        self.emit_raw("griddepcontrol.launch_dependents;");
    }

    /// Synchronizes all threads within the CTA at barrier 0 (`bar.sync 0`).
    pub fn bar_sync(&mut self) {
        self.emit_inst(DslInst::BarSync, "bar.sync 0;");
    }

    /// Synchronizes `thread_count` threads on named barrier `bar_id` (`bar.sync {bar_id}, {thread_count}`).
    pub fn bar_sync_named(&mut self, bar_id: u32, thread_count: u32) {
        self.emit_inst(
            DslInst::NamedBarSync {
                bar_id,
                thread_count,
            },
            format!("bar.sync {bar_id}, {thread_count};"),
        );
    }

    /// Arrives without waiting on named barrier `bar_id` for `thread_count` participating threads (`bar.arrive {bar_id}, {thread_count}`).
    pub fn bar_arrive_named(&mut self, bar_id: u32, thread_count: u32) {
        self.emit_raw(format!("bar.arrive {bar_id}, {thread_count};"));
    }

    /// Increases the calling warpgroup's register budget to `reg_count` (`setmaxnreg.inc.sync.aligned.u32`).
    pub fn setmaxnreg_inc(&mut self, reg_count: u32) {
        assert!(
            (24..=255).contains(&reg_count) && reg_count.is_multiple_of(8),
            "PTX register budget must be a multiple of 8 in 24..=255, got {reg_count}"
        );
        self.emit_inst(
            DslInst::SetMaxNReg {
                regs: reg_count,
                is_inc: true,
            },
            format!("setmaxnreg.inc.sync.aligned.u32 {reg_count};"),
        );
    }

    /// Decreases the calling warpgroup's register budget to `reg_count` (`setmaxnreg.dec.sync.aligned.u32`).
    pub fn setmaxnreg_dec(&mut self, reg_count: u32) {
        assert!(
            (24..=255).contains(&reg_count) && reg_count.is_multiple_of(8),
            "PTX register budget must be a multiple of 8 in 24..=255, got {reg_count}"
        );
        self.emit_inst(
            DslInst::SetMaxNReg {
                regs: reg_count,
                is_inc: false,
            },
            format!("setmaxnreg.dec.sync.aligned.u32 {reg_count};"),
        );
    }

    /// Arrives at and waits on the cluster-wide CTA barrier (`barrier.cluster.arrive` + `barrier.cluster.wait`).
    pub fn cluster_sync(&mut self) {
        self.emit_raw("barrier.cluster.arrive;");
        self.emit_raw("barrier.cluster.wait;");
    }

    // --- Predicates & structured control flow ---

    fn compare_u32(&mut self, cmp: CmpOp, lhs_r: Reg32, rhs_u32: U32Operand) -> Pred {
        let dst_p = self.alloc_p();
        self.emit_inst(
            DslInst::SetpU32 {
                dst_p,
                cmp,
                lhs_r,
                rhs_u32,
            },
            format!("setp.{}.u32 {dst_p}, {lhs_r}, {rhs_u32};", cmp.as_str()),
        );
        dst_p
    }

    fn compare_f32(&mut self, cmp: CmpOp, lhs_f: RegF32, rhs_f: RegF32) -> Pred {
        let dst_p = self.alloc_p();
        self.emit_inst(
            DslInst::SetpF32 {
                dst_p,
                cmp,
                lhs_f,
                rhs_f,
            },
            format!("setp.{}.f32 {dst_p}, {lhs_f}, {rhs_f};", cmp.as_str()),
        );
        dst_p
    }

    /// Compares `f32` `a > b` into a predicate register (`setp.gt.f32`).
    pub fn setp_gt_f32(&mut self, a: RegF32, b: RegF32) -> Pred {
        self.compare_f32(CmpOp::Gt, a, b)
    }

    /// Compares `f32` `a >= b` into a predicate register (`setp.ge.f32`).
    pub fn setp_ge_f32(&mut self, a: RegF32, b: RegF32) -> Pred {
        self.compare_f32(CmpOp::Ge, a, b)
    }

    /// Compares `f32` `a < b` into a predicate register (`setp.lt.f32`).
    pub fn setp_lt_f32(&mut self, a: RegF32, b: RegF32) -> Pred {
        self.compare_f32(CmpOp::Lt, a, b)
    }

    /// Compares `f32` `a <= b` into a predicate register (`setp.le.f32`).
    pub fn setp_le_f32(&mut self, a: RegF32, b: RegF32) -> Pred {
        self.compare_f32(CmpOp::Le, a, b)
    }

    /// Compares `f32` `a == b` into a predicate register (`setp.eq.f32`).
    pub fn setp_eq_f32(&mut self, a: RegF32, b: RegF32) -> Pred {
        self.compare_f32(CmpOp::Eq, a, b)
    }

    /// Compares `f32` `a != b` into a predicate register (`setp.ne.f32`).
    pub fn setp_ne_f32(&mut self, a: RegF32, b: RegF32) -> Pred {
        self.compare_f32(CmpOp::Ne, a, b)
    }

    /// Compares unsigned `a >= b` into a predicate register (`setp.ge.u32`).
    pub fn setp_ge_u32(&mut self, a: Reg32, b: Reg32) -> Pred {
        self.compare_u32(CmpOp::Ge, a, U32Operand::Reg(b))
    }

    /// Compares signed `a >= imm` into a predicate register (`setp.ge.s32`).
    pub fn setp_ge_s32_imm(&mut self, a: Reg32, imm: i32) -> Pred {
        let p = self.alloc_p();
        self.emit_raw(format!("setp.ge.s32 {p}, {a}, {imm};"));
        p
    }

    /// Compares unsigned `a < b` into a predicate register (`setp.lt.u32`).
    pub fn setp_lt_u32(&mut self, a: Reg32, b: Reg32) -> Pred {
        self.compare_u32(CmpOp::Lt, a, U32Operand::Reg(b))
    }

    /// Compares unsigned `a < c` into a predicate register (`setp.lt.u32`).
    pub fn setp_lt_u32_imm(&mut self, a: Reg32, c: u32) -> Pred {
        self.compare_u32(CmpOp::Lt, a, U32Operand::Imm(c))
    }

    /// Compares unsigned `a > b` into a predicate register (`setp.gt.u32`).
    pub fn setp_gt_u32(&mut self, a: Reg32, b: Reg32) -> Pred {
        self.compare_u32(CmpOp::Gt, a, U32Operand::Reg(b))
    }

    /// Compares unsigned `a == b` into a predicate register (`setp.eq.u32`).
    pub fn setp_eq_u32(&mut self, a: Reg32, b: Reg32) -> Pred {
        self.compare_u32(CmpOp::Eq, a, U32Operand::Reg(b))
    }

    /// Compares unsigned `a == c` into a predicate register (`setp.eq.u32`).
    pub fn setp_eq_u32_imm(&mut self, a: Reg32, c: u32) -> Pred {
        self.compare_u32(CmpOp::Eq, a, U32Operand::Imm(c))
    }

    /// Compares unsigned `a != c` into a predicate register (`setp.ne.u32`).
    pub fn setp_ne_u32_imm(&mut self, a: Reg32, c: u32) -> Pred {
        self.compare_u32(CmpOp::Ne, a, U32Operand::Imm(c))
    }

    /// Branches to the kernel exit label `L_DONE` when `cond` is true.
    pub fn return_if(&mut self, cond: Pred) {
        self.has_done_label = true;
        let done = self.done_label.clone();
        self.emit_inst(
            DslInst::ReturnIf { pred: cond },
            format!("@{cond} bra {done};"),
        );
    }

    /// Emits a structured conditional block executed when `cond` is true.
    pub fn if_then(&mut self, cond: Pred, body: impl FnOnce(&mut Self)) {
        let site_id = self.site_id();
        let end_lbl = self.fresh_label("ENDIF");
        self.emit_ptx(format!("@!{cond} bra {end_lbl};"));
        let then_body = self.scope(body);
        self.emit_label(&end_lbl);
        self.record(DslStmt::If {
            site_id,
            cond,
            then_body,
            else_body: Vec::new(),
        });
    }

    /// Emits a structured two-branch conditional selecting `then_body` or `else_body` on `cond`.
    pub fn if_else(
        &mut self,
        cond: Pred,
        then_body: impl FnOnce(&mut Self),
        else_body: impl FnOnce(&mut Self),
    ) {
        let site_id = self.site_id();
        let else_lbl = self.fresh_label("ELSE");
        let end_lbl = self.fresh_label("ENDIF");
        self.emit_ptx(format!("@!{cond} bra {else_lbl};"));
        let then_body = self.scope(then_body);
        self.emit_ptx(format!("bra {end_lbl};"));
        self.emit_label(&else_lbl);
        let else_body = self.scope(else_body);
        self.emit_label(&end_lbl);
        self.record(DslStmt::If {
            site_id,
            cond,
            then_body,
            else_body,
        });
    }

    /// Emits a canonical `while (iv <= bound)` signed loop with `iv += 1` back-edge.
    pub fn while_le_s32(&mut self, iv: Reg32, bound: Reg32, body: impl FnOnce(&mut Self, Reg32)) {
        let hdr = self.fresh_label("LOOP");
        let exit = self.fresh_label("EXIT");
        let p_exit = self.alloc_p();
        self.emit_label(&hdr);
        self.emit_raw(format!("setp.gt.s32 {p_exit}, {iv}, {bound};"));
        self.emit_raw(format!("@{p_exit} bra {exit};"));
        body(self, iv);
        self.emit_raw(format!("add.s32 {iv}, {iv}, 1;"));
        self.emit_raw(format!("bra {hdr};"));
        self.emit_label(&exit);
    }

    /// Emits a canonical `while (iv < bound)` unsigned loop with `iv += step` back-edge.
    pub fn while_lt_u32_step(
        &mut self,
        iv: Reg32,
        bound: Reg32,
        step: u32,
        body: impl FnOnce(&mut Self, Reg32),
    ) {
        let hdr = self.fresh_label("LOOP");
        let exit = self.fresh_label("EXIT");
        let site_id = self.site_id();
        let before = self.program.regs;
        let p_loop = self.alloc_p();
        self.emit_label(&hdr);
        self.emit_ptx(format!("setp.lt.u32 {p_loop}, {iv}, {bound};"));
        self.emit_ptx(format!("@!{p_loop} bra {exit};"));
        let body = self.scope(|kb| body(kb, iv));
        self.emit_ptx(format!("add.u32 {iv}, {iv}, {step};"));
        self.emit_ptx(format!("bra {hdr};"));
        self.emit_label(&exit);
        self.record(DslStmt::counted_loop(
            site_id, iv, bound, step, p_loop, before, body,
        ));
    }

    /// Finishes construction and returns `(vkir_json, canonical_ptx, static_smem_bytes)`
    /// when every emitted operation is representable in certified IR.
    pub fn finish_vkir_json(self) -> Result<(String, String, u32), &'static str> {
        if !self.ir_complete || !self.scopes.is_empty() {
            return Err(
                "kernel contains an operation or open scope not representable in certified IR",
            );
        }
        let json = self.program.to_vkir_json()?;
        let (ptx, bytes) = self.finish();
        Ok((json, ptx, bytes))
    }

    /// Finishes construction and emits deterministic canonical `.version 8.7` PTX for the configured target.
    pub fn finish(self) -> (String, u32) {
        let static_smem = self.program.static_smem_bytes;
        let mut out = String::new();
        let _ = writeln!(
            out,
            ".version 8.7\n.target {}\n.address_size 64",
            self.program.target_sm
        );
        for sm in self.program.shared.iter().filter(|sm| sm.is_extern) {
            let _ = writeln!(
                out,
                ".extern .shared .align {} .b8 {}[];",
                sm.align(),
                sm.name
            );
        }
        let _ = write!(out, ".visible .entry {}(", self.program.entry);
        for (idx, (ty, name)) in self.program.params.iter().enumerate() {
            if idx > 0 {
                out.push_str(", ");
            }
            match ty {
                ParamType::U64 => {
                    let _ = write!(out, ".param .u64 {name}");
                }
                ParamType::U32 => {
                    let _ = write!(out, ".param .u32 {name}");
                }
                ParamType::TensorMap => {
                    let _ = write!(out, ".param .align 64 .b8 {name}[128]");
                }
            }
        }
        if let Some(max_regs) = self.program.maxnreg {
            let _ = write!(out, ")\n.maxnreg {max_regs}\n{{\n");
        } else {
            out.push_str(")\n{\n");
        }

        if self.program.regs.p > 0 {
            let _ = writeln!(out, "    .reg .pred %p<{}>;", self.program.regs.p);
        }
        if self.program.regs.h > 0 {
            let _ = writeln!(out, "    .reg .b16 %h<{}>;", self.program.regs.h);
        }
        if self.program.regs.r > 0 {
            let _ = writeln!(out, "    .reg .b32 %r<{}>;", self.program.regs.r);
        }
        if self.program.regs.rd > 0 {
            let _ = writeln!(out, "    .reg .b64 %rd<{}>;", self.program.regs.rd);
        }
        if self.program.regs.f > 0 {
            let _ = writeln!(out, "    .reg .f32 %f<{}>;", self.program.regs.f);
        }
        for sm in self.program.shared.iter().filter(|sm| !sm.is_extern) {
            let _ = writeln!(
                out,
                "    .shared .align {} .{} {}[{}];",
                sm.align.bytes(),
                sm.elem_type,
                sm.name,
                sm.count
            );
        }
        for line in &self.body {
            out.push_str(line);
            out.push('\n');
        }
        if self.has_done_label {
            let _ = writeln!(out, "{}:", self.done_label);
        }
        out.push_str("    ret;\n}\n");
        (out, static_smem)
    }
}
