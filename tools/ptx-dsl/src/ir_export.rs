//! Typed canonical instructions and deterministic, dependency-free VKIR output.

use crate::builder::{ParamType, Pred, Reg16, Reg32, Reg64, RegF32, SmemRegion};
use std::collections::BTreeSet;
use std::fmt::Write as _;

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct RegCounts {
    pub p: u32,
    pub h: u32,
    pub r: u32,
    pub rd: u32,
    pub f: u32,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct DslProgram {
    pub entry: String,
    pub target_sm: &'static str,
    pub maxnreg: Option<u32>,
    pub params: Vec<(ParamType, String)>,
    pub shared: Vec<SmemRegion>,
    pub static_smem_bytes: u32,
    pub regs: RegCounts,
    pub body: Vec<DslStmt>,
}

#[derive(Debug)]
enum IrExportError {
    UnsupportedInstruction { message: &'static str },
}

impl DslProgram {
    pub(crate) fn to_vkir_json(&self) -> Result<String, &'static str> {
        let mut out = String::from(r#"{"format":"vkir-1","entry":"#);
        write_string(&mut out, &self.entry);
        out.push_str(r#","target_sm":"#);
        write_string(&mut out, self.target_sm);
        out.push_str(r#","maxnreg":"#);
        if let Some(n) = self.maxnreg {
            n.write_json(&mut out);
        } else {
            out.push_str("null");
        }
        out.push_str(r#","params":"#);
        self.params.write_json(&mut out);
        out.push_str(r#","shared":"#);
        self.shared.write_json(&mut out);
        let RegCounts { p, h, r, rd, f } = self.regs;
        let _ = write!(
            out,
            r#","regs":{{"p":{p},"h":{h},"r":{r},"rd":{rd},"f":{f}}},"body":"#
        );
        DslStmt::write_body(&self.body, &mut out)
            .map_err(|IrExportError::UnsupportedInstruction { message }| message)?;
        out.push('}');
        Ok(out)
    }
}

fn write_string(out: &mut String, text: &str) {
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\0'..='\u{1f}' => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            _ => out.push(c),
        }
    }
    out.push('"');
}

trait WriteJson {
    fn write_json(&self, out: &mut String);
}

impl<T: WriteJson> WriteJson for [T] {
    fn write_json(&self, out: &mut String) {
        out.push('[');
        for (i, item) in self.iter().enumerate() {
            if i != 0 {
                out.push(',');
            }
            item.write_json(out);
        }
        out.push(']');
    }
}

impl WriteJson for (ParamType, String) {
    fn write_json(&self, out: &mut String) {
        let kind = match self.0 {
            ParamType::U64 => "u64",
            ParamType::U32 => "u32",
            ParamType::TensorMap => "tensor_map",
        };
        out.push_str(r#"{"name":"#);
        write_string(out, &self.1);
        let _ = write!(out, r#","kind":"{kind}"}}"#);
    }
}

impl WriteJson for SmemRegion {
    fn write_json(&self, out: &mut String) {
        out.push_str(r#"{"name":"#);
        write_string(out, self.name());
        let _ = write!(
            out,
            r#","align":{},"elem_kind":"{}","elem_bytes":{},"count":{},"is_extern":{}}}"#,
            self.align(),
            self.elem_type,
            self.elem_bytes,
            self.count,
            self.is_extern
        );
    }
}

macro_rules! scalar_json {
    ($($ty:ty),*) => {$(
        impl WriteJson for $ty {
            fn write_json(&self, out: &mut String) {
                let _ = write!(out, "{self}");
            }
        }
    )*};
}
scalar_json!(u32, u64, bool);

macro_rules! register_json {
    ($($ty:ty),*) => {$(
        impl WriteJson for $ty {
            fn write_json(&self, out: &mut String) {
                self.0.write_json(out);
            }
        }
    )*};
}
register_json!(Pred, Reg16, Reg32, Reg64, RegF32);

macro_rules! string_enum {
    ($name:ident { $($(#[$attr:meta])* $variant:ident => $text:literal),+ $(,)? }) => {
        #[derive(Clone, Copy, Debug)]
        pub(crate) enum $name { $($(#[$attr])* $variant),+ }
        impl $name {
            pub(crate) fn as_str(self) -> &'static str {
                match self { $(Self::$variant => $text),+ }
            }
        }
        impl WriteJson for $name {
            fn write_json(&self, out: &mut String) {
                write_string(out, self.as_str());
            }
        }
    };
}

string_enum!(SpecialReg {
    TidX => "tid_x",
    #[cfg_attr(not(test), expect(dead_code, reason = "No public thread Y reader"))]
    TidY => "tid_y",
    #[cfg_attr(not(test), expect(dead_code, reason = "No public thread Z reader"))]
    TidZ => "tid_z",
    LaneId => "lane_id",
    CtaIdX => "cta_id_x", CtaIdY => "cta_id_y", CtaIdZ => "cta_id_z",
    NCtaIdX => "ncta_id_x", NCtaIdY => "ncta_id_y", NCtaIdZ => "ncta_id_z",
});
string_enum!(CmpOp { Eq => "eq", Ne => "ne", Lt => "lt", Le => "le", Gt => "gt", Ge => "ge" });

#[derive(Clone, Copy, Debug)]
pub(crate) enum U32Operand {
    Reg(Reg32),
    Imm(u32),
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum F32Operand {
    Reg(RegF32),
    Bits(u32),
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum MbarTarget {
    StaticRegion(u32),
    AddrReg(Reg32),
}

impl WriteJson for U32Operand {
    fn write_json(&self, out: &mut String) {
        let _ = match self {
            Self::Reg(r) => write!(out, "{{\"reg\":{}}}", r.0),
            Self::Imm(v) => write!(out, "{{\"imm\":{v}}}"),
        };
    }
}

impl WriteJson for F32Operand {
    fn write_json(&self, out: &mut String) {
        let _ = match self {
            Self::Reg(r) => write!(out, "{{\"reg\":{}}}", r.0),
            Self::Bits(bits) => write!(out, "{{\"bits\":{bits}}}"),
        };
    }
}

impl WriteJson for MbarTarget {
    fn write_json(&self, out: &mut String) {
        let _ = match self {
            Self::StaticRegion(id) => write!(out, "{{\"static_region\":{id}}}"),
            Self::AddrReg(r) => write!(out, "{{\"addr_reg\":{}}}", r.0),
        };
    }
}

// Keep the instruction fields and their wire order in one place. The comparison
// field is named `cmp` because `op` is the instruction discriminator.
macro_rules! instructions {
    (
        $($name:ident $( { $($field:ident: $ty:ty),+ $(,)? } )? => $op:literal;)*
        @unsupported
        $($other:ident { $($operand:ident: $operand_ty:ty),+ };)*
    ) => {
        #[derive(Clone, Debug)]
        pub(crate) enum DslInst {
            $($name $( { $($field: $ty),+ } )?,)*
            $($other { $($operand: $operand_ty),+ },)*
        }
        #[cfg(test)]
        const CERTIFIED_OPCODES: [&str; 57] = [$($op),*];

        impl DslInst {
            fn write_json(&self, out: &mut String) -> Result<(), IrExportError> {
                match self {
                    $(Self::$name $( { $($field),+ } )? => {
                        out.push_str(concat!("{\"op\":\"", $op, "\""));
                        $($(
                            out.push_str(concat!(",\"", stringify!($field), "\":"));
                            $field.write_json(out);
                        )+)?
                    })*
                    $(Self::$other { $($operand),+ } => {
                        let _ = ($($operand,)+);
                        return Err(IrExportError::UnsupportedInstruction {
                            message: concat!("unsupported instruction in certified IR: ", stringify!($other)),
                        });
                    })*
                }
                out.push('}');
                Ok(())
            }
        }
    };
}

instructions! {
    LoadParamU32 { dst_r: Reg32, param_id: u32 } => "load_param_u32";
    LoadParamU64 { dst_rd: Reg64, param_id: u32 } => "load_param_u64";
    LoadParamTensorMap { dst_rd: Reg64, param_id: u32 } => "load_param_tensor_map";
    ReadSpecial { dst_r: Reg32, reg: SpecialReg } => "read_special";
    MovU32 { dst_r: Reg32, src_u32: U32Operand } => "mov_u32";
    MovF32 { dst_f: RegF32, src_f32: F32Operand } => "mov_f32";
    SmemBase { dst_r: Reg32, region_id: u32 } => "smem_base";

    AddU32 { dst_r: Reg32, lhs_r: Reg32, rhs_u32: U32Operand } => "add_u32";
    SubU32 { dst_r: Reg32, lhs_r: Reg32, rhs_u32: U32Operand } => "sub_u32";
    MulLoU32 { dst_r: Reg32, lhs_r: Reg32, rhs_u32: U32Operand } => "mul_lo_u32";
    MadLoU32 { dst_r: Reg32, a_r: Reg32, b_u32: U32Operand, c_r: Reg32 } => "mad_lo_u32";
    MinU32 { dst_r: Reg32, lhs_r: Reg32, rhs_r: Reg32 } => "min_u32";
    ShlB32 { dst_r: Reg32, src_r: Reg32, shift: u32 } => "shl_b32";
    ShrU32 { dst_r: Reg32, src_r: Reg32, shift: u32 } => "shr_u32";
    AndB32 { dst_r: Reg32, src_r: Reg32, mask: u32 } => "and_b32";
    XorB32 { dst_r: Reg32, lhs_r: Reg32, rhs_u32: U32Operand } => "xor_b32";
    SelpU32 { dst_r: Reg32, a_u32: U32Operand, b_u32: U32Operand, pred: Pred } => "selp_u32";
    CvtU64U32 { dst_rd: Reg64, src_r: Reg32 } => "cvt_u64_u32";
    OrB64Imm { dst_rd: Reg64, src_rd: Reg64, imm64: u64 } => "or_b64_imm";
    AddU64 { dst_rd: Reg64, lhs_rd: Reg64, rhs_rd: Reg64 } => "add_u64";
    AddU64Imm { dst_rd: Reg64, lhs_rd: Reg64, imm64: u64 } => "add_u64_imm";
    MulWideU32 { dst_rd: Reg64, lhs_r: Reg32, rhs_u32: U32Operand } => "mul_wide_u32";

    SetpU32 { dst_p: Pred, cmp: CmpOp, lhs_r: Reg32, rhs_u32: U32Operand } => "setp_u32";

    AddF32 { dst_f: RegF32, lhs_f: RegF32, rhs_f32: F32Operand } => "add_f32";
    SubF32 { dst_f: RegF32, lhs_f: RegF32, rhs_f: RegF32 } => "sub_f32";
    MulF32 { dst_f: RegF32, lhs_f: RegF32, rhs_f32: F32Operand } => "mul_f32";
    FmaRnF32 { dst_f: RegF32, a_f: RegF32, b_f: RegF32, c_f: RegF32 } => "fma_rn_f32";
    MaxF32 { dst_f: RegF32, lhs_f: RegF32, rhs_f: RegF32 } => "max_f32";
    SelpF32 { dst_f: RegF32, a_f32: F32Operand, b_f: RegF32, pred: Pred } => "selp_f32";
    Ex2ApproxF32 { dst_f: RegF32, src_f: RegF32, ftz: bool } => "ex2_approx_f32";
    RcpApproxFtzF32 { dst_f: RegF32, src_f: RegF32 } => "rcp_approx_ftz_f32";
    CvtRnBf16x2F32 { dst_r: Reg32, hi_f: RegF32, lo_f: RegF32 } => "cvt_rn_bf16x2_f32";
    ShflSyncBflyF32 { dst_f: RegF32, src_f: RegF32, offset: u32, clamp: u32, membermask: u32 } => "shfl_sync_bfly_f32";

    LdGlobalF32 { dst_f: RegF32, addr_rd: Reg64 } => "ld_global_f32";
    StGlobalF32 { addr_rd: Reg64, val_f: RegF32 } => "st_global_f32";
    LdGlobalBf16ToF32 { dst_f: RegF32, tmp_h: Reg16, addr_rd: Reg64 } => "ld_global_bf16_to_f32";
    StGlobalF32AsBf16 { addr_rd: Reg64, tmp_h: Reg16, val_f: RegF32 } => "st_global_f32_as_bf16";
    LdMatrixX4B16 { dst_r4: [Reg32; 4], addr_r: Reg32, trans: bool } => "ld_matrix_x4_b16";
    StMatrixX4B16 { addr_r: Reg32, vals_r4: [Reg32; 4], trans: bool } => "st_matrix_x4_b16";

    TmaLoadG2S { map_id: u32, desc_rd: Reg64, dst_smem: Reg32, coords: Vec<Reg32>, mbar: MbarTarget } => "tma_load_g2s";
    TmaStoreS2G { map_id: u32, desc_rd: Reg64, coords: Vec<Reg32>, src_smem: Reg32 } => "tma_store_s2g";
    BulkCommitGroup => "bulk_commit_group";
    BulkWaitGroup { max_pending: u32, read_only: bool } => "bulk_wait_group";
    FenceProxyAsyncSharedCta => "fence_proxy_async_shared_cta";
    BarSync => "bar_sync";
    MbarrierInit { target: MbarTarget, expected_arrivals: u32 } => "mbarrier_init";
    FenceMbarrierInitReleaseCluster => "fence_mbarrier_init_release_cluster";
    MbarrierArriveExpectTx { target: MbarTarget, tx_bytes: u32 } => "mbarrier_arrive_expect_tx";
    MbarrierArrive { target: MbarTarget } => "mbarrier_arrive";
    MbarrierWaitParity { target: MbarTarget, parity: U32Operand, pred: Pred } => "mbarrier_wait_parity";
    SetMaxNReg { regs: u32, is_inc: bool } => "set_max_n_reg";

    MmaSyncBf16M16N8K16 { d_f4: [RegF32; 4], a_r4: [Reg32; 4], b_r2: [Reg32; 2], c_f4: [RegF32; 4] } => "mma_sync_bf16_m16n8k16";
    WgmmaFence => "wgmma_fence";
    WgmmaMmaAsyncSsBf16 { d_regs: Vec<RegF32>, desc_a: Reg64, desc_b: Reg64, n_dim: u32, scale_d: bool, trans_a: bool, trans_b: bool } => "wgmma_mma_async_ss_bf16";
    WgmmaMmaAsyncRsBf16 { d_regs: Vec<RegF32>, a_r4: [Reg32; 4], desc_b: Reg64, n_dim: u32, scale_d: bool, trans_b: bool } => "wgmma_mma_async_rs_bf16";
    WgmmaCommitGroup => "wgmma_commit_group";
    WgmmaWaitGroup { max_pending: u32 } => "wgmma_wait_group";

    // These builder operations still emit PTX but have no certified wire opcode.
    @unsupported
    SetpF32 { dst_p: Pred, cmp: CmpOp, lhs_f: RegF32, rhs_f: RegF32 };
    AndPred { dst_p: Pred, lhs_p: Pred, rhs_p: Pred };
    OrPred { dst_p: Pred, lhs_p: Pred, rhs_p: Pred };
    MinF32 { dst_f: RegF32, lhs_f: RegF32, rhs_f: RegF32 };
    LdSharedU32 { dst_r: Reg32, addr_r: Reg32 };
    StSharedU32 { addr_r: Reg32, val_r: Reg32 };
    LdMatrixX2B16 { dst_r2: [Reg32; 2], addr_r: Reg32, trans: bool };
    StMatrixX2B16 { addr_r: Reg32, vals_r2: [Reg32; 2], trans: bool };
    NamedBarSync { bar_id: u32, thread_count: u32 };
    ReturnIf { pred: Pred };
}

#[derive(Clone, Debug)]
pub(crate) enum DslStmt {
    Inst {
        site_id: u32,
        inst: DslInst,
    },
    If {
        site_id: u32,
        cond: Pred,
        then_body: Vec<DslStmt>,
        else_body: Vec<DslStmt>,
    },
    WhileLtU32 {
        site_id: u32,
        iv: Reg32,
        limit: Reg32,
        step: u32,
        cond_pred: Pred,
        loop_state_u32: Vec<Reg32>,
        loop_state_f32: Vec<RegF32>,
        body: Vec<DslStmt>,
    },
}

impl DslStmt {
    pub(crate) fn counted_loop(
        site_id: u32,
        iv: Reg32,
        limit: Reg32,
        step: u32,
        cond_pred: Pred,
        before: RegCounts,
        body: Vec<Self>,
    ) -> Self {
        let mut r = BTreeSet::new();
        let mut f = BTreeSet::new();
        Self::collect_writes(&body, &mut r, &mut f);
        r.remove(&iv);
        Self::WhileLtU32 {
            site_id,
            iv,
            limit,
            step,
            cond_pred,
            loop_state_u32: r.into_iter().filter(|reg| reg.0 < before.r).collect(),
            loop_state_f32: f.into_iter().filter(|reg| reg.0 < before.f).collect(),
            body,
        }
    }

    fn collect_writes(body: &[Self], r: &mut BTreeSet<Reg32>, f: &mut BTreeSet<RegF32>) {
        for stmt in body {
            match stmt {
                Self::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    Self::collect_writes(then_body, r, f);
                    Self::collect_writes(else_body, r, f);
                }
                // The inner loop's implicit induction update is a write in the enclosing body.
                Self::WhileLtU32 {
                    iv,
                    loop_state_u32,
                    loop_state_f32,
                    ..
                } => {
                    r.insert(*iv);
                    r.extend(loop_state_u32);
                    f.extend(loop_state_f32);
                }
                // Only these builder operations accept existing destinations.
                Self::Inst { inst, .. } => match inst {
                    DslInst::MovU32 { dst_r, .. }
                    | DslInst::XorB32 { dst_r, .. }
                    | DslInst::SelpU32 { dst_r, .. } => {
                        r.insert(*dst_r);
                    }
                    DslInst::MovF32 { dst_f, .. }
                    | DslInst::MulF32 { dst_f, .. }
                    | DslInst::AddF32 { dst_f, .. }
                    | DslInst::FmaRnF32 { dst_f, .. } => {
                        f.insert(*dst_f);
                    }
                    DslInst::MmaSyncBf16M16N8K16 { d_f4, .. } => f.extend(d_f4),
                    DslInst::WgmmaMmaAsyncSsBf16 { d_regs, .. }
                    | DslInst::WgmmaMmaAsyncRsBf16 { d_regs, .. } => f.extend(d_regs),
                    _ => {}
                },
            }
        }
    }

    fn write_body(body: &[Self], out: &mut String) -> Result<(), IrExportError> {
        out.push('[');
        for (i, stmt) in body.iter().enumerate() {
            if i != 0 {
                out.push(',');
            }
            stmt.write_json(out)?;
        }
        out.push(']');
        Ok(())
    }

    fn write_json(&self, out: &mut String) -> Result<(), IrExportError> {
        match self {
            Self::Inst { site_id, inst } => {
                let _ = write!(out, r#"{{"stmt":"inst","site_id":{site_id},"inst":"#);
                inst.write_json(out)?;
            }
            Self::If {
                site_id,
                cond,
                then_body,
                else_body,
            } => {
                let _ = write!(
                    out,
                    r#"{{"stmt":"if","site_id":{site_id},"cond":{},"then_body":"#,
                    cond.0
                );
                Self::write_body(then_body, out)?;
                out.push_str(r#","else_body":"#);
                Self::write_body(else_body, out)?;
            }
            Self::WhileLtU32 {
                site_id,
                iv,
                limit,
                step,
                cond_pred,
                loop_state_u32,
                loop_state_f32,
                body,
            } => {
                let _ = write!(
                    out,
                    r#"{{"stmt":"while_lt_u32","site_id":{site_id},"iv":{},"limit":{},"step":{step},"cond_pred":{},"loop_state_u32":"#,
                    iv.0, limit.0, cond_pred.0
                );
                loop_state_u32.write_json(out);
                out.push_str(r#","loop_state_f32":"#);
                loop_state_f32.write_json(out);
                out.push_str(r#","body":"#);
                Self::write_body(body, out)?;
            }
        }
        out.push('}');
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{BTreeSet, CERTIFIED_OPCODES, DslInst, IrExportError, SpecialReg};
    use crate::{
        AtomicScope, ExternSmemArena, KernelBuilder, Mbarrier, MmaAcc, Pred, Reg32, SmemAlign,
        SwizzleLayout, SwizzledTile,
    };

    fn export(kb: KernelBuilder) -> String {
        let legacy = kb.clone().finish();
        let (json, ptx, bytes) = kb.clone().finish_vkir_json().expect("modeled program");
        assert_eq!((ptx, bytes), legacy);
        assert_eq!(kb.finish_vkir_json().expect("repeat export").0, json);
        json
    }

    #[test]
    fn nested_control_flow_has_exact_wire_format_and_preorder_sites() {
        let mut kb = KernelBuilder::new("nested");
        kb.maxnreg(168);
        let limit = kb.param_u32("end");
        let iv = kb.const_u32(0);
        let acc = kb.const_f32(-0.0);
        let cond = kb.setp_lt_u32(iv, limit);
        kb.if_else(
            cond,
            |kb| {
                kb.while_lt_u32_step(iv, limit, 2, |kb, _| {
                    kb.if_then(cond, |kb| {
                        let next = kb.add_f32_imm(acc, 1.0);
                        kb.assign_f32(acc, next);
                    });
                });
            },
            KernelBuilder::fence_proxy_async_shared_cta,
        );
        kb.bar_sync();
        assert_eq!(
            export(kb),
            concat!(
                r#"{"format":"vkir-1","entry":"nested","target_sm":"sm_120a","maxnreg":168,"#,
                r#""params":[{"name":"end","kind":"u32"}],"shared":[],"regs":{"p":2,"h":0,"r":2,"rd":0,"f":2},"body":["#,
                r#"{"stmt":"inst","site_id":1,"inst":{"op":"load_param_u32","dst_r":0,"param_id":0}},"#,
                r#"{"stmt":"inst","site_id":2,"inst":{"op":"mov_u32","dst_r":1,"src_u32":{"imm":0}}},"#,
                r#"{"stmt":"inst","site_id":3,"inst":{"op":"mov_f32","dst_f":0,"src_f32":{"bits":2147483648}}},"#,
                r#"{"stmt":"inst","site_id":4,"inst":{"op":"setp_u32","dst_p":0,"cmp":"lt","lhs_r":1,"rhs_u32":{"reg":0}}},"#,
                r#"{"stmt":"if","site_id":5,"cond":0,"then_body":["#,
                r#"{"stmt":"while_lt_u32","site_id":6,"iv":1,"limit":0,"step":2,"cond_pred":1,"loop_state_u32":[],"loop_state_f32":[0],"body":["#,
                r#"{"stmt":"if","site_id":7,"cond":0,"then_body":["#,
                r#"{"stmt":"inst","site_id":8,"inst":{"op":"add_f32","dst_f":1,"lhs_f":0,"rhs_f32":{"bits":1065353216}}},"#,
                r#"{"stmt":"inst","site_id":9,"inst":{"op":"mov_f32","dst_f":0,"src_f32":{"reg":1}}}],"else_body":[]}"#,
                r#"]}],"else_body":[{"stmt":"inst","site_id":10,"inst":{"op":"fence_proxy_async_shared_cta"}}]},"#,
                r#"{"stmt":"inst","site_id":11,"inst":{"op":"bar_sync"}}]}"#,
            )
        );
    }

    #[test]
    fn names_escape_json_control_characters_and_preserve_unicode() {
        let mut kb = KernelBuilder::new_sm90("a\"\\\n\r\t\u{1f}λ");
        kb.param_ptr("a\0");
        kb.declare_shared("b\u{8}", SmemAlign::B4, "u32", 4, 3);
        assert_eq!(
            export(kb),
            concat!(
                r#"{"format":"vkir-1","entry":"a\"\\\n\r\t\u001fλ","target_sm":"sm_90","maxnreg":null,"#,
                r#""params":[{"name":"a\u0000","kind":"u64"}],"#,
                r#""shared":[{"name":"b\u0008","align":4,"elem_kind":"u32","elem_bytes":4,"count":3,"is_extern":false}],"#,
                r#""regs":{"p":0,"h":0,"r":0,"rd":1,"f":0},"body":[{"stmt":"inst","site_id":1,"inst":{"op":"load_param_u64","dst_rd":0,"param_id":0}}]}"#,
            )
        );
    }

    #[test]
    fn nested_loops_track_only_preexisting_written_registers_in_id_order() {
        let mut kb = KernelBuilder::new("loops");
        let outer = kb.const_u32(0);
        let end = kb.const_u32(20);
        let inner = kb.const_u32(0);
        let parity = kb.const_u32(0);
        let sum = kb.const_f32(0.0);
        kb.while_lt_u32_step(outer, end, 4, |kb, i| {
            let slot = kb.const_u32(0);
            let temp = kb.const_f32(1.0);
            kb.while_lt_u32_step(inner, end, 1, |kb, j| {
                let cond = kb.setp_eq_u32(i, j);
                kb.if_else(
                    cond,
                    |kb| {
                        kb.selp_u32_imm_into(slot, 0, slot, cond);
                        kb.xor_b32_imm_into(parity, parity, 1);
                        kb.add_f32_into(temp, sum, temp);
                    },
                    |kb| {
                        kb.assign_u32(parity, j);
                        kb.fma_f32_into(sum, temp, temp, sum);
                        kb.mul_f32_into(sum, sum, temp);
                    },
                );
            });
        });
        let json = export(kb);
        assert!(json.contains(
            r#""iv":0,"limit":1,"step":4,"cond_pred":0,"loop_state_u32":[2,3],"loop_state_f32":[0]"#
        ));
        assert!(json.contains(r#""iv":2,"limit":1,"step":1,"cond_pred":1,"loop_state_u32":[3,4],"loop_state_f32":[0,1]"#));
    }

    fn tensor_map_json() -> String {
        let mut kb = KernelBuilder::new("transfer");
        kb.param_ptr("ptr");
        let src = kb.param_tensor_map("src");
        let x = kb.param_u32("x");
        let dst = kb.param_tensor_map("dst");
        let ready = Mbarrier::declare(&mut kb, "ready");
        let mut arena = ExternSmemArena::declare(&mut kb, "arena");
        let barrier = arena.alloc(8, SmemAlign::B16);
        let tile = arena.alloc(128, SmemAlign::B256);
        let base = arena.base_addr(&mut kb);
        let done = Mbarrier::from_addr(barrier.addr(&mut kb));
        let addr = tile.addr(&mut kb);
        ready.init_cta(&mut kb, 1);
        done.init_cta_nofence(&mut kb, 1);
        ready.expect_tx_cta(&mut kb, 128);
        assert!(src.load_g2s(&mut kb, addr, &[], &ready).is_err());
        src.load_g2s(&mut kb, addr, &[x, base], &ready)
            .expect("load");
        ready.wait_parity(&mut kb, 1);
        done.arrive_cta(&mut kb);
        done.wait_parity_reg(&mut kb, x);
        kb.fence_proxy_async_shared_cta();
        dst.store_s2g(&mut kb, &[x], addr).expect("store");
        kb.cp_async_bulk_commit_group();
        kb.cp_async_bulk_wait_group_read(1);
        kb.cp_async_bulk_wait_group(0);
        assert_eq!(kb.static_smem_bytes(), 8);
        export(kb)
    }

    #[test]
    fn tensor_maps_and_barriers_use_distinct_map_param_and_region_indices() {
        let json = tensor_map_json();
        assert_eq!(json.matches(r#""op":"smem_base""#).count(), 3);
        assert_eq!(json.matches(r#""op":"tma_load_g2s""#).count(), 1);
        for expected in [
            r#"{"name":"dst","kind":"tensor_map"}"#,
            r#"{"op":"load_param_tensor_map","dst_rd":2,"param_id":3}"#,
            r#"{"name":"ready","align":16,"elem_kind":"b64","elem_bytes":8,"count":1,"is_extern":false}"#,
            r#"{"name":"arena","align":256,"elem_kind":"b8","elem_bytes":1,"count":0,"is_extern":true}"#,
            r#"{"op":"smem_base","dst_r":3,"region_id":1}"#,
            r#"{"op":"add_u32","dst_r":4,"lhs_r":3,"rhs_u32":{"imm":256}}"#,
            r#"{"op":"mbarrier_init","target":{"static_region":0},"expected_arrivals":1}"#,
            r#"{"op":"fence_mbarrier_init_release_cluster"}"#,
            r#"{"op":"mbarrier_arrive_expect_tx","target":{"static_region":0},"tx_bytes":128}"#,
            r#"{"op":"tma_load_g2s","map_id":0,"desc_rd":1,"dst_smem":4,"coords":[0,1],"mbar":{"static_region":0}}"#,
            r#"{"op":"mbarrier_wait_parity","target":{"static_region":0},"parity":{"imm":1},"pred":0}"#,
            r#"{"op":"mbarrier_arrive","target":{"addr_reg":2}}"#,
            r#"{"op":"mbarrier_wait_parity","target":{"addr_reg":2},"parity":{"reg":0},"pred":1}"#,
            r#"{"op":"fence_proxy_async_shared_cta"}"#,
            r#"{"op":"tma_store_s2g","map_id":1,"desc_rd":2,"coords":[0],"src_smem":4}"#,
            r#"{"op":"bulk_commit_group"}"#,
            r#"{"op":"bulk_wait_group","max_pending":1,"read_only":true}"#,
            r#"{"op":"bulk_wait_group","max_pending":0,"read_only":false}"#,
        ] {
            assert!(json.contains(expected), "missing {expected}");
        }
    }

    fn matrix_json() -> String {
        let mut kb = KernelBuilder::new("fragments");
        let tile = kb.declare_shared("tile", SmemAlign::B128, "b8", 1, 2048);
        let addr = kb.smem_base(&tile);
        let iv = kb.const_u32(0);
        let end = kb.param_u32("end");
        let mut acc = MmaAcc::zero(&mut kb);
        kb.while_lt_u32_step(iv, end, 16, |kb, _| {
            let a = kb.ldmatrix_x4_b16(addr);
            let [b0, b1, ..] = kb.ldmatrix_x4_trans_b16(addr);
            acc.mma_bf16(kb, a, [b0, b1]);
            kb.stmatrix_x4_b16(addr, a, true);
        });
        let shuffled = kb.shfl_bfly_f32(acc.regs()[2], 8);
        kb.cvt_rn_bf16x2_f32(shuffled, acc.regs()[0]);
        export(kb)
    }

    #[test]
    fn matrix_fragments_and_shuffle_keep_exact_operands() {
        let json = matrix_json();
        for expected in [
            r#""loop_state_u32":[],"loop_state_f32":[0,1,2,3]"#,
            r#"{"op":"ld_matrix_x4_b16","dst_r4":[3,4,5,6],"addr_r":0,"trans":false}"#,
            r#"{"op":"ld_matrix_x4_b16","dst_r4":[7,8,9,10],"addr_r":0,"trans":true}"#,
            r#"{"op":"mma_sync_bf16_m16n8k16","d_f4":[0,1,2,3],"a_r4":[3,4,5,6],"b_r2":[7,8],"c_f4":[0,1,2,3]}"#,
            r#"{"op":"st_matrix_x4_b16","addr_r":0,"vals_r4":[3,4,5,6],"trans":true}"#,
            r#"{"op":"shfl_sync_bfly_f32","dst_f":4,"src_f":2,"offset":8,"clamp":31,"membermask":4294967295}"#,
            r#"{"op":"cvt_rn_bf16x2_f32","dst_r":11,"hi_f":4,"lo_f":0}"#,
        ] {
            assert!(json.contains(expected), "missing {expected}");
        }
    }

    fn wgmma_json() -> String {
        let mut kb = KernelBuilder::new_sm90a("warpgroup");
        let iv = kb.const_u32(0);
        let end = kb.param_u32("end");
        let arena = ExternSmemArena::declare(&mut kb, "arena");
        let addr = arena.base_addr(&mut kb);
        let a = kb.gmma_smem_desc(addr, SwizzleLayout::Xor128B);
        let b = kb.gmma_desc_add_byte_offset(a, 32);
        let ss = MmaAcc::zero(&mut kb).regs();
        let rs = MmaAcc::zero(&mut kb).regs();
        assert!(kb.wgmma_ss_bf16_f32(&ss[..3], a, b, true).is_err());
        kb.setmaxnreg_inc(168);
        kb.while_lt_u32_step(iv, end, 16, |kb, _| {
            let regs = kb.ldmatrix_x4_trans_b16(addr);
            kb.wgmma_fence();
            kb.wgmma_ss_bf16_f32_trans(&ss, a, b, false, true, false)
                .expect("shared operands");
            kb.wgmma_rs_bf16_f32_trans_b(&rs, regs, b, true)
                .expect("register operand");
            kb.wgmma_commit_group();
            kb.wgmma_wait_group(0);
        });
        kb.bar_sync();
        export(kb)
    }

    #[test]
    fn wgmma_tracks_both_accumulators_and_descriptor_flags() {
        let json = wgmma_json();
        for expected in [
            r#""target_sm":"sm_90a""#,
            r#"{"op":"shr_u32","dst_r":3,"src_r":2,"shift":4}"#,
            r#"{"op":"and_b32","dst_r":4,"src_r":3,"mask":16383}"#,
            r#"{"op":"cvt_u64_u32","dst_rd":0,"src_r":4}"#,
            r#"{"op":"or_b64_imm","dst_rd":1,"src_rd":0,"imm64":4611686293305360384}"#,
            r#"{"op":"add_u64_imm","dst_rd":2,"lhs_rd":1,"imm64":2}"#,
            r#"{"op":"set_max_n_reg","regs":168,"is_inc":true}"#,
            r#""loop_state_u32":[],"loop_state_f32":[0,1,2,3,4,5,6,7]"#,
            r#"{"op":"wgmma_fence"}"#,
            r#"{"op":"wgmma_mma_async_ss_bf16","d_regs":[0,1,2,3],"desc_a":1,"desc_b":2,"n_dim":8,"scale_d":false,"trans_a":true,"trans_b":false}"#,
            r#"{"op":"wgmma_mma_async_rs_bf16","d_regs":[4,5,6,7],"a_r4":[5,6,7,8],"desc_b":2,"n_dim":8,"scale_d":true,"trans_b":true}"#,
            r#"{"op":"wgmma_commit_group"}"#,
            r#"{"op":"wgmma_wait_group","max_pending":0}"#,
        ] {
            assert!(json.contains(expected), "missing {expected}");
        }
    }

    fn elementwise_json() -> String {
        let mut kb = KernelBuilder::new("elementwise");
        let ptr = kb.param_ptr("data");
        let tid = kb.tid_x();
        let addr = kb.global_addr_1d(ptr, tid, 2);
        let x = kb.ld_global_bf16_as_f32(addr);
        let y = kb.ld_global_f32(ptr);
        let pred = kb.setp_lt_u32_imm(tid, 32);
        let selected = kb.selp_f32_imm(f32::from_bits(0x7fc00001), x, pred);
        let sum = kb.add_f32(selected, y);
        kb.st_global_f32_as_bf16(addr, sum);
        kb.st_global_f32(ptr, x);
        export(kb)
    }

    #[test]
    fn elementwise_memory_and_comparison_preserve_typed_operands() {
        let json = elementwise_json();
        for expected in [
            r#""regs":{"p":1,"h":2,"r":1,"rd":3,"f":4}"#,
            r#"{"op":"read_special","dst_r":0,"reg":"tid_x"}"#,
            r#"{"op":"mul_wide_u32","dst_rd":1,"lhs_r":0,"rhs_u32":{"imm":2}}"#,
            r#"{"op":"add_u64","dst_rd":2,"lhs_rd":0,"rhs_rd":1}"#,
            r#"{"op":"ld_global_bf16_to_f32","dst_f":0,"tmp_h":0,"addr_rd":2}"#,
            r#"{"op":"ld_global_f32","dst_f":1,"addr_rd":0}"#,
            r#"{"op":"setp_u32","dst_p":0,"cmp":"lt","lhs_r":0,"rhs_u32":{"imm":32}}"#,
            r#"{"op":"selp_f32","dst_f":2,"a_f32":{"bits":2143289345},"b_f":0,"pred":0}"#,
            r#"{"op":"add_f32","dst_f":3,"lhs_f":2,"rhs_f32":{"reg":1}}"#,
            r#"{"op":"st_global_f32_as_bf16","addr_rd":2,"tmp_h":1,"val_f":3}"#,
            r#"{"op":"st_global_f32","addr_rd":0,"val_f":0}"#,
        ] {
            assert!(json.contains(expected), "missing {expected}");
        }
    }

    fn arithmetic_json() -> String {
        let mut kb = KernelBuilder::new("arithmetic");
        let i = kb.tid_x();
        let n = kb.param_u32("n");
        let remaining = kb.sub_u32(n, i);
        let pair = kb.mul_lo_u32_imm(i, 2);
        let offset = kb.mad_lo_u32(pair, n, i);
        let count = kb.min_u32(remaining, pair);
        let bytes = kb.shl_b32_imm(count, 2);
        let mask = kb.xor_b32(bytes, offset);
        let pred = kb.setp_lt_u32(i, n);
        kb.selp_u32(mask, i, pred);

        let x = kb.const_f32(1.0);
        let y = kb.const_f32(2.0);
        let diff = kb.sub_f32(y, x);
        let product = kb.mul_f32(diff, x);
        let sum = kb.fma_f32(x, y, product);
        let max = kb.max_f32(diff, sum);
        let exp = kb.ex2_approx_f32(max);
        kb.rcp_approx_ftz_f32(exp);
        export(kb)
    }

    #[test]
    fn arithmetic_preserves_typed_operands() {
        let json = arithmetic_json();
        for expected in [
            r#"{"op":"sub_u32","dst_r":2,"lhs_r":1,"rhs_u32":{"reg":0}}"#,
            r#"{"op":"mul_lo_u32","dst_r":3,"lhs_r":0,"rhs_u32":{"imm":2}}"#,
            r#"{"op":"mad_lo_u32","dst_r":4,"a_r":3,"b_u32":{"reg":1},"c_r":0}"#,
            r#"{"op":"min_u32","dst_r":5,"lhs_r":2,"rhs_r":3}"#,
            r#"{"op":"shl_b32","dst_r":6,"src_r":5,"shift":2}"#,
            r#"{"op":"xor_b32","dst_r":7,"lhs_r":6,"rhs_u32":{"reg":4}}"#,
            r#"{"op":"selp_u32","dst_r":8,"a_u32":{"reg":7},"b_u32":{"reg":0},"pred":0}"#,
            r#"{"op":"sub_f32","dst_f":2,"lhs_f":1,"rhs_f":0}"#,
            r#"{"op":"mul_f32","dst_f":3,"lhs_f":2,"rhs_f32":{"reg":0}}"#,
            r#"{"op":"fma_rn_f32","dst_f":4,"a_f":0,"b_f":1,"c_f":3}"#,
            r#"{"op":"max_f32","dst_f":5,"lhs_f":2,"rhs_f":4}"#,
            r#"{"op":"ex2_approx_f32","dst_f":6,"src_f":5,"ftz":false}"#,
            r#"{"op":"rcp_approx_ftz_f32","dst_f":7,"src_f":6}"#,
        ] {
            assert!(json.contains(expected), "missing {expected}");
        }
    }

    #[test]
    fn all_certified_instructions_export_through_the_builder() {
        let programs = [
            arithmetic_json(),
            elementwise_json(),
            matrix_json(),
            tensor_map_json(),
            wgmma_json(),
        ];
        let opcodes: BTreeSet<_> = programs
            .iter()
            .flat_map(|json| json.split(r#""op":""#).skip(1))
            .map(|rest| rest.split_once('"').expect("opcode terminator").0)
            .collect();
        assert_eq!(opcodes.len(), 57);
        assert_eq!(opcodes, BTreeSet::from(CERTIFIED_OPCODES));
    }

    #[test]
    fn read_special_exports_all_canonical_register_names() {
        for (reg, name) in [
            (SpecialReg::TidX, "tid_x"),
            (SpecialReg::TidY, "tid_y"),
            (SpecialReg::TidZ, "tid_z"),
            (SpecialReg::LaneId, "lane_id"),
            (SpecialReg::CtaIdX, "cta_id_x"),
            (SpecialReg::CtaIdY, "cta_id_y"),
            (SpecialReg::CtaIdZ, "cta_id_z"),
            (SpecialReg::NCtaIdX, "ncta_id_x"),
            (SpecialReg::NCtaIdY, "ncta_id_y"),
            (SpecialReg::NCtaIdZ, "ncta_id_z"),
        ] {
            let mut json = String::new();
            DslInst::ReadSpecial {
                dst_r: Reg32(2),
                reg,
            }
            .write_json(&mut json)
            .expect("special register");
            assert_eq!(
                json,
                format!(r#"{{"op":"read_special","dst_r":2,"reg":"{name}"}}"#)
            );
        }
    }

    #[test]
    fn unsupported_instructions_write_no_opcode() {
        for inst in [
            DslInst::ReturnIf { pred: Pred(0) },
            DslInst::LdSharedU32 {
                dst_r: Reg32(1),
                addr_r: Reg32(0),
            },
        ] {
            let mut json = String::new();
            assert!(matches!(
                inst.write_json(&mut json),
                Err(IrExportError::UnsupportedInstruction { .. })
            ));
            assert!(json.is_empty());
        }
    }

    #[test]
    fn pruned_instructions_still_emit_ptx_but_reject_the_entire_export() {
        fn check<T>(
            kb: &KernelBuilder,
            name: &str,
            ptx: &str,
            emit: impl FnOnce(&mut KernelBuilder) -> T,
        ) {
            let mut copy = kb.clone();
            emit(&mut copy);
            assert!(copy.clone().finish().0.contains(ptx), "missing {ptx}");
            assert_eq!(
                copy.finish_vkir_json().expect_err(name),
                format!("unsupported instruction in certified IR: {name}")
            );
        }

        let mut kb = KernelBuilder::new("ptx_only");
        let addr = kb.const_u32(0);
        let limit = kb.const_u32(8);
        let pred = kb.setp_lt_u32(addr, limit);
        let x = kb.const_f32(1.0);
        check(&kb, "SetpF32", "setp.ge.f32", |kb| kb.setp_ge_f32(x, x));
        check(&kb, "AndPred", "and.pred", |kb| kb.and_pred(pred, pred));
        check(&kb, "OrPred", "or.pred", |kb| kb.or_pred(pred, pred));
        check(&kb, "MinF32", "min.f32", |kb| kb.min_f32(x, x));
        check(&kb, "LdSharedU32", "ld.shared.u32", |kb| {
            kb.ld_shared_u32(addr)
        });
        check(&kb, "StSharedU32", "st.shared.u32", |kb| {
            kb.st_shared_u32(addr, limit)
        });
        check(
            &kb,
            "LdMatrixX2B16",
            "ldmatrix.sync.aligned.m8n8.x2",
            |kb| kb.ldmatrix_x2_trans_b16(addr),
        );
        check(
            &kb,
            "StMatrixX2B16",
            "stmatrix.sync.aligned.m8n8.x2",
            |kb| kb.stmatrix_x2_b16(addr, [addr, limit], false),
        );
        check(&kb, "NamedBarSync", "bar.sync 1, 128", |kb| {
            kb.bar_sync_named(1, 128)
        });
        check(&kb, "ReturnIf", "bra L_DONE", |kb| {
            kb.if_else(pred, KernelBuilder::bar_sync, |kb| {
                kb.while_lt_u32_step(addr, limit, 1, |kb, _| kb.return_if(pred));
            });
            kb.bar_sync();
        });
    }

    #[test]
    fn unmodeled_ptx_and_open_scopes_cannot_export_partial_ir() {
        let mut kb = KernelBuilder::new("legacy");
        let ptr = kb.param_ptr("ptr");
        let tid = kb.tid_x();
        let pred = kb.setp_eq_u32_imm(tid, 0);
        let mut copy = kb.clone();
        let tile = SwizzledTile::declare(&mut copy, "tile", 8, SwizzleLayout::Xor128B);
        let dst = tile.swizzled_addr(&mut copy, tid);
        tile.cp_async_16b(&mut copy, dst, ptr);
        assert!(
            copy.clone()
                .finish()
                .0
                .contains("cp.async.cg.shared.global")
        );
        assert!(copy.finish_vkir_json().is_err());
        let mut unknown = kb.clone();
        unknown.declare_shared("scratch", SmemAlign::B4, "b32", 4, 8);
        assert!(unknown.finish_vkir_json().is_err());
        kb.if_then(pred, |kb| {
            assert!(kb.clone().finish_vkir_json().is_err());
            kb.multimem_red_release_add_u32(AtomicScope::Sys, ptr, 1);
        });
        kb.bar_sync();
        assert!(kb.clone().finish().0.contains("multimem.red.release.sys"));
        assert!(kb.finish_vkir_json().is_err());
    }
}
