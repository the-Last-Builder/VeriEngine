//! Strict JSON for canonical kernel programs and untrusted proof witnesses.
//! Lowering preserves declaration order, register numbers, and statement sites.

use serde::{Deserialize, Deserializer, Serialize};
use verikernel_certified::{
    AttentionWitness, AttnRowStateWitness, AxisPartitionWitness, ElementwiseWitness,
    GemmAccBinding, GemmWitness, KernelWitness, RingChannelWitness, StageSliceWitness,
    TilePartitionWitness, TileRole,
};
use verikernel_ptx_semantics::{
    F32Operand, KernelInst, KernelProgram, KernelStmt, MbarTarget, ParityOperand, Pred, Reg16,
    Reg32, Reg64, RegF32, SpecialReg, U32Operand,
};
use verikernel_spec_io::{LaunchBinding, LoweringTables, OpSpec, lower_launch_to_core};
pub use verikernel_spec_io::{
    LaunchParam as VkirParamJson, LaunchParamKind as ParamKindJson, LaunchShared as VkirSharedJson,
    LaunchSharedKind as SharedElemKindJson,
};
use verikernel_spec_model::{CmpOp, CoreLaunch, CoreOpSpec, DimExpr, SwizzleKind};

const VKIR_FORMAT: &str = "vkir-1";

fn deserialize_format<'de, D: Deserializer<'de>>(d: D) -> Result<String, D::Error> {
    let format = String::deserialize(d)?;
    if format != VKIR_FORMAT {
        return Err(serde::de::Error::custom(format!(
            "expected {VKIR_FORMAT}, got `{format}`"
        )));
    }
    Ok(format)
}

fn deserialize_target<'de, D: Deserializer<'de>>(d: D) -> Result<String, D::Error> {
    let target = String::deserialize(d)?;
    match target.as_str() {
        "sm_90" | "sm_90a" | "sm_120" | "sm_120a" => Ok(target),
        _ => Err(serde::de::Error::custom(format!(
            "unsupported VKIR target `{target}`"
        ))),
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VkirProgramJson {
    #[serde(deserialize_with = "deserialize_format")]
    pub format: String,
    pub entry: String,
    #[serde(deserialize_with = "deserialize_target")]
    pub target_sm: String,
    #[serde(deserialize_with = "Option::deserialize")]
    pub maxnreg: Option<u32>,
    pub params: Vec<VkirParamJson>,
    pub shared: Vec<VkirSharedJson>,
    pub regs: VkirRegsJson,
    pub body: Vec<VkirStmtJson>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VkirRegsJson {
    pub p: u32,
    pub h: u32,
    pub r: u32,
    pub rd: u32,
    pub f: u32,
}

// The destination field's core type determines the register class for each bare JSON id.
trait WireConvert<T> {
    fn convert(&self) -> T;
}

macro_rules! copy_fields {
    ($($ty:ty),*) => {$(
        impl WireConvert<$ty> for $ty {
            fn convert(&self) -> $ty { *self }
        }
    )*};
}
copy_fields!(u32, u64, bool, Option<u8>);

macro_rules! registers {
    ($($reg:ident),*) => {$(
        impl WireConvert<$reg> for u32 {
            fn convert(&self) -> $reg { $reg { id: *self } }
        }
    )*};
}
registers!(Reg32, Reg64, RegF32, Reg16, Pred);

impl WireConvert<u32> for RegF32 {
    fn convert(&self) -> u32 {
        self.id
    }
}

impl<T, S: WireConvert<T>> WireConvert<Vec<T>> for Vec<S> {
    fn convert(&self) -> Vec<T> {
        self.iter().map(WireConvert::convert).collect()
    }
}

impl<T, const N: usize> WireConvert<[T; N]> for [u32; N]
where
    u32: WireConvert<T>,
{
    fn convert(&self) -> [T; N] {
        self.map(|id| id.convert())
    }
}

macro_rules! wire_enum {
    ($wire:ident => $core:ident { $($(#[$attr:meta])* $variant:ident),+ $(,)? }) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
        #[serde(rename_all = "snake_case", deny_unknown_fields)]
        pub enum $wire { $($(#[$attr])* $variant),+ }

        impl WireConvert<$core> for $wire {
            fn convert(&self) -> $core {
                match self { $(Self::$variant => $core::$variant),+ }
            }
        }
        impl WireConvert<$wire> for $core {
            fn convert(&self) -> $wire {
                match self { $(Self::$variant => $wire::$variant),+ }
            }
        }
    };
}

wire_enum!(CmpOpJson => CmpOp { Eq, Ne, Lt, Le, Gt, Ge });
wire_enum!(SpecialRegJson => SpecialReg {
    TidX, TidY, TidZ, LaneId, CtaIdX, CtaIdY, CtaIdZ,
    #[serde(rename = "ncta_id_x")] NCtaIdX,
    #[serde(rename = "ncta_id_y")] NCtaIdY,
    #[serde(rename = "ncta_id_z")] NCtaIdZ,
});
wire_enum!(SwizzleKindJson => SwizzleKind {
    Linear,
    #[serde(rename = "pad16b")] Pad16B,
    #[serde(rename = "xor32b")] Xor32B,
    #[serde(rename = "xor64b")] Xor64B,
    #[serde(rename = "xor128b")] Xor128B,
});
wire_enum!(TileRoleJson => TileRole { ContractLhs, ContractRhs, AttnQ, AttnK, AttnV, EpilogueOut });

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum U32OperandJson {
    Reg(u32),
    Imm(u32),
}

impl WireConvert<U32Operand> for U32OperandJson {
    fn convert(&self) -> U32Operand {
        match *self {
            Self::Reg(id) => U32Operand::Reg { reg: Reg32 { id } },
            Self::Imm(val) => U32Operand::Imm { val },
        }
    }
}

impl WireConvert<ParityOperand> for U32OperandJson {
    fn convert(&self) -> ParityOperand {
        match *self {
            Self::Reg(id) => ParityOperand::Reg { reg: Reg32 { id } },
            Self::Imm(val) => ParityOperand::Imm { val },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum F32OperandJson {
    Reg(u32),
    Bits(u32),
}

impl WireConvert<F32Operand> for F32OperandJson {
    fn convert(&self) -> F32Operand {
        match *self {
            Self::Reg(id) => F32Operand::Reg { reg: RegF32 { id } },
            Self::Bits(bits) => F32Operand::Bits { bits },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum MbarTargetJson {
    StaticRegion(u32),
    AddrReg(u32),
}

impl WireConvert<MbarTarget> for MbarTargetJson {
    fn convert(&self) -> MbarTarget {
        match *self {
            Self::StaticRegion(region_id) => MbarTarget::StaticRegion { region_id },
            Self::AddrReg(id) => MbarTarget::AddrReg { addr: Reg32 { id } },
        }
    }
}

// Define the wire fields and their one-to-one lowering together. Empty structs, unlike
// internally tagged unit variants, reject extra fields during deserialization.
macro_rules! tagged_ir {
    ($wire:ident => $core:ident, $tag:literal, [$($unit:ident),*], {
        $($(#[$attr:meta])* $variant:ident { $($(#[$field_attr:meta])* $field:ident: $ty:ty),+ $(,)? }),+ $(,)?
    }) => {
        #[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
        #[serde(tag = $tag, rename_all = "snake_case", deny_unknown_fields)]
        pub enum $wire {
            $($unit {},)*
            $($(#[$attr])* $variant { $($(#[$field_attr])* $field: $ty),+ }),+
        }
        impl WireConvert<$core> for $wire {
            fn convert(&self) -> $core {
                match self {
                    $(Self::$unit {} => $core::$unit,)*
                    $(Self::$variant { $($field),+ } => $core::$variant { $($field: $field.convert()),+ }),+
                }
            }
        }
    };
}

tagged_ir!(VkirStmtJson => KernelStmt, "stmt", [], {
    Inst { site_id: u32, inst: VkirInstJson },
    If { site_id: u32, cond: u32, then_body: Vec<VkirStmtJson>, else_body: Vec<VkirStmtJson> },
    WhileLtU32 {
        site_id: u32, iv: u32, limit: u32, step: u32, cond_pred: u32,
        loop_state_u32: Vec<u32>, loop_state_f32: Vec<u32>, body: Vec<VkirStmtJson>,
    },
});

tagged_ir!(VkirInstJson => KernelInst, "op", [
    BulkCommitGroup, FenceProxyAsyncSharedCta, BarSync, FenceMbarrierInitReleaseCluster,
    WgmmaFence, WgmmaCommitGroup
], {
    LoadParamU32 { dst_r: u32, param_id: u32 },
    LoadParamU64 { dst_rd: u32, param_id: u32 },
    LoadParamTensorMap { dst_rd: u32, param_id: u32 },
    ReadSpecial { dst_r: u32, reg: SpecialRegJson },
    MovU32 { dst_r: u32, src_u32: U32OperandJson },
    MovF32 { dst_f: u32, src_f32: F32OperandJson },
    SmemBase { dst_r: u32, region_id: u32 },
    AddU32 { dst_r: u32, lhs_r: u32, rhs_u32: U32OperandJson },
    SubU32 { dst_r: u32, lhs_r: u32, rhs_u32: U32OperandJson },
    MulLoU32 { dst_r: u32, lhs_r: u32, rhs_u32: U32OperandJson },
    MadLoU32 { dst_r: u32, a_r: u32, b_u32: U32OperandJson, c_r: u32 },
    MinU32 { dst_r: u32, lhs_r: u32, rhs_r: u32 },
    ShlB32 { dst_r: u32, src_r: u32, shift: u32 },
    ShrU32 { dst_r: u32, src_r: u32, shift: u32 },
    AndB32 { dst_r: u32, src_r: u32, mask: u32 },
    XorB32 { dst_r: u32, lhs_r: u32, rhs_u32: U32OperandJson },
    SelpU32 { dst_r: u32, a_u32: U32OperandJson, b_u32: U32OperandJson, pred: u32 },
    CvtU64U32 { dst_rd: u32, src_r: u32 },
    OrB64Imm { dst_rd: u32, src_rd: u32, imm64: u64 },
    AddU64 { dst_rd: u32, lhs_rd: u32, rhs_rd: u32 },
    AddU64Imm { dst_rd: u32, lhs_rd: u32, imm64: u64 },
    MulWideU32 { dst_rd: u32, lhs_r: u32, rhs_u32: U32OperandJson },
    SetpU32 { dst_p: u32, #[serde(rename = "cmp")] op: CmpOpJson, lhs_r: u32, rhs_u32: U32OperandJson },
    AddF32 { dst_f: u32, lhs_f: u32, rhs_f32: F32OperandJson },
    SubF32 { dst_f: u32, lhs_f: u32, rhs_f: u32 },
    MulF32 { dst_f: u32, lhs_f: u32, rhs_f32: F32OperandJson },
    FmaRnF32 { dst_f: u32, a_f: u32, b_f: u32, c_f: u32 },
    MaxF32 { dst_f: u32, lhs_f: u32, rhs_f: u32 },
    SelpF32 { dst_f: u32, a_f32: F32OperandJson, b_f: u32, pred: u32 },
    Ex2ApproxF32 { dst_f: u32, src_f: u32, ftz: bool },
    RcpApproxFtzF32 { dst_f: u32, src_f: u32 },
    #[serde(rename = "cvt_rn_bf16x2_f32")]
    CvtRnBf16x2F32 { dst_r: u32, hi_f: u32, lo_f: u32 },
    ShflSyncBflyF32 { dst_f: u32, src_f: u32, offset: u32, clamp: u32, membermask: u32 },
    LdGlobalF32 { dst_f: u32, addr_rd: u32 },
    StGlobalF32 { addr_rd: u32, val_f: u32 },
    LdGlobalBf16ToF32 { dst_f: u32, tmp_h: u32, addr_rd: u32 },
    StGlobalF32AsBf16 { addr_rd: u32, tmp_h: u32, val_f: u32 },
    #[serde(rename = "ld_matrix_x4_b16")]
    LdMatrixX4B16 { dst_r4: [u32; 4], addr_r: u32, trans: bool },
    #[serde(rename = "st_matrix_x4_b16")]
    StMatrixX4B16 { addr_r: u32, vals_r4: [u32; 4], trans: bool },
    #[serde(rename = "tma_load_g2s")]
    TmaLoadG2S { map_id: u32, desc_rd: u32, dst_smem: u32, coords: Vec<u32>, mbar: MbarTargetJson },
    #[serde(rename = "tma_store_s2g")]
    TmaStoreS2G { map_id: u32, desc_rd: u32, coords: Vec<u32>, src_smem: u32 },
    BulkWaitGroup { max_pending: u32, read_only: bool },
    MbarrierInit { target: MbarTargetJson, expected_arrivals: u32 },
    MbarrierArriveExpectTx { target: MbarTargetJson, tx_bytes: u32 },
    MbarrierArrive { target: MbarTargetJson },
    MbarrierWaitParity { target: MbarTargetJson, parity: U32OperandJson, pred: u32 },
    #[serde(rename = "set_max_n_reg")]
    SetMaxNReg { regs: u32, is_inc: bool },
    #[serde(rename = "mma_sync_bf16_m16n8k16")]
    MmaSyncBf16M16N8K16 { d_f4: [u32; 4], a_r4: [u32; 4], b_r2: [u32; 2], c_f4: [u32; 4] },
    WgmmaMmaAsyncSsBf16 {
        d_regs: Vec<u32>, desc_a: u32, desc_b: u32, n_dim: u32, scale_d: bool, trans_a: bool, trans_b: bool,
    },
    WgmmaMmaAsyncRsBf16 {
        d_regs: Vec<u32>, a_r4: [u32; 4], desc_b: u32, n_dim: u32, scale_d: bool, trans_b: bool,
    },
    WgmmaWaitGroup { max_pending: u32 },
});

/// Parse the untrusted structured kernel, without inferring any omitted declarations.
pub fn parse_vkir_json(raw: &str) -> Result<VkirProgramJson, String> {
    serde_json::from_str(raw).map_err(|e| format!("invalid VKIR JSON: {e}"))
}

tagged_ir!(DimExprJson => DimExpr, "kind", [], {
    Const { val: u64 },
    Dim { dim_id: u32 },
    DivConst { dim_id: u32, divisor: u64 },
    CdivConst { dim_id: u32, divisor: u64 },
});

impl WireConvert<DimExprJson> for DimExpr {
    fn convert(&self) -> DimExprJson {
        match *self {
            Self::Const { val } => DimExprJson::Const { val },
            Self::Dim { dim_id } => DimExprJson::Dim { dim_id },
            Self::DivConst { dim_id, divisor } => DimExprJson::DivConst { dim_id, divisor },
            Self::CdivConst { dim_id, divisor } => DimExprJson::CdivConst { dim_id, divisor },
        }
    }
}

// Keep the core free of serde while checking both directions against its exact field names.
macro_rules! witness_struct {
    ($wire:ident => $core:ident { $($field:ident: $ty:ty),+ $(,)? }) => {
        #[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
        #[serde(deny_unknown_fields)]
        pub struct $wire { $(pub $field: $ty),+ }

        impl WireConvert<$core> for $wire {
            fn convert(&self) -> $core {
                $core { $($field: self.$field.convert()),+ }
            }
        }
        impl WireConvert<$wire> for $core {
            fn convert(&self) -> $wire {
                $wire { $($field: self.$field.convert()),+ }
            }
        }
    };
}

witness_struct!(TileSliceJson => StageSliceWitness {
    smem_region_id: u32,
    base_offset: u32,
    stage_stride: u32,
    tile_bytes: u32,
    map_id: u32,
    buf_id: u32,
    swizzle: SwizzleKindJson,
    role: TileRoleJson,
    logical_rows: u32,
    logical_cols: u32,
    row_offset_in_cta: u32,
    col_offset_in_cta: u32,
});

witness_struct!(RingChannelJson => RingChannelWitness {
    full_mb_region: u32,
    empty_mb_region: u32,
    n_stages: u32,
    consumer_threads: u32,
    stage_tx_bytes: u32,
    slices: Vec<TileSliceJson>,
});

witness_struct!(AxisPartitionJson => AxisPartitionWitness {
    dim_expr: DimExprJson,
    cta_axis: Option<u8>,
    reversed_cta: bool,
    tile_size: u32,
    sub_tiles: u32,
    sub_tile_order: Vec<u32>,
    sub_tile_inverse: Vec<u32>,
});

witness_struct!(TilePartitionJson => TilePartitionWitness {
    out_buf_id: u32,
    axes: Vec<AxisPartitionJson>,
});

witness_struct!(AccumulatorBindingJson => GemmAccBinding {
    m_tile_idx: u32,
    n_tile_idx: u32,
    regs: Vec<u32>,
});

witness_struct!(GemmWitnessJson => GemmWitness {
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    producer_wg: u32,
    consumer_wgs: Vec<u32>,
    ring: RingChannelJson,
    uses_wgmma: bool,
    acc_bindings: Vec<AccumulatorBindingJson>,
    epilogue_partition: TilePartitionJson,
});

witness_struct!(RowStateJson => AttnRowStateWitness {
    row_in_warp: u32,
    m_reg: u32,
    l_reg: u32,
    o_regs: Vec<u32>,
});

witness_struct!(AttentionWitnessJson => AttentionWitness {
    tile_q: u32,
    tile_kv: u32,
    head_dim: u32,
    gqa_group: u32,
    producer_wg: u32,
    consumer_wgs: Vec<u32>,
    q_mb_region: u32,
    q_tx_bytes: u32,
    q_slices: Vec<TileSliceJson>,
    kv_ring: RingChannelJson,
    uses_wgmma: bool,
    reverse_q_cta_z: bool,
    scale_in_log2_domain: bool,
    causal_mask_neg_bits: u32,
    neg_init_bits: u32,
    row_states: Vec<RowStateJson>,
    epilogue_partition: TilePartitionJson,
});

witness_struct!(ElementwiseWitnessJson => ElementwiseWitness {
    items_per_thread: u32,
    partition: TilePartitionJson,
});

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ProofWitnessJson {
    Gemm(GemmWitnessJson),
    Attention(AttentionWitnessJson),
    Elementwise(ElementwiseWitnessJson),
}

pub fn parse_proof_json(raw: &str) -> Result<ProofWitnessJson, String> {
    serde_json::from_str(raw).map_err(|e| format!("invalid proof JSON: {e}"))
}

/// Preserve all untrusted witness claims; only the core checker can validate them.
pub fn witness_from_json(w: &ProofWitnessJson) -> Result<KernelWitness, String> {
    Ok(match w {
        ProofWitnessJson::Gemm(g) => KernelWitness::Gemm(g.convert()),
        ProofWitnessJson::Attention(a) => KernelWitness::Attention(a.convert()),
        ProofWitnessJson::Elementwise(e) => KernelWitness::Elementwise(e.convert()),
    })
}

pub fn witness_to_json(w: &KernelWitness) -> ProofWitnessJson {
    match w {
        KernelWitness::Gemm(g) => ProofWitnessJson::Gemm(g.convert()),
        KernelWitness::Attention(a) => ProofWitnessJson::Attention(a.convert()),
        KernelWitness::Elementwise(e) => ProofWitnessJson::Elementwise(e.convert()),
    }
}

/// Bind the launch ABI to a structured kernel without reordering or inferring arguments.
pub fn lower_launch_and_vkir_to_core(
    spec: &OpSpec,
    launch: &LaunchBinding,
    ir: &VkirProgramJson,
) -> Result<(CoreOpSpec, CoreLaunch, KernelProgram, LoweringTables), String> {
    if ir.format != VKIR_FORMAT {
        return Err(format!("expected {VKIR_FORMAT}, got `{}`", ir.format));
    }
    if ir.entry != launch.entry {
        return Err(format!(
            "expected entry `{}`, got `{}`",
            launch.entry, ir.entry
        ));
    }
    if ir.target_sm != launch.target_sm {
        return Err(format!(
            "expected target `{}`, got `{}`",
            launch.target_sm, ir.target_sm
        ));
    }
    let (core_spec, core_launch, tables) =
        lower_launch_to_core(spec, launch, &ir.params, &ir.shared, ir.maxnreg)?;
    let program = KernelProgram {
        reg_p_count: ir.regs.p,
        reg_h_count: ir.regs.h,
        reg_r_count: ir.regs.r,
        reg_rd_count: ir.regs.rd,
        reg_f_count: ir.regs.f,
        body: ir.body.convert(),
    };
    Ok((core_spec, core_launch, program, tables))
}

// Exercise the actual entry ABI and aligned shared layout independently of the instruction tree.
#[cfg(test)]
pub(crate) fn corpus_declarations(
    spec: &str,
    launch: &str,
    ptx: &str,
) -> (OpSpec, LaunchBinding, VkirProgramJson) {
    use crate::ptx::parse_ptx;
    use serde_json::json;

    let spec = OpSpec::from_json_str(spec).unwrap();
    let launch = LaunchBinding::from_json_str(launch).unwrap();
    let module = parse_ptx(ptx).unwrap();
    let entry = &module.entries[0];
    let params: Vec<_> = entry
        .params
        .iter()
        .map(|p| {
            let kind = match (p.dtype.as_str(), p.align, p.array_len) {
                ("b8", Some(64), Some(128)) => "tensor_map",
                ("u32", None, None) => "u32",
                other => panic!("unexpected corpus parameter: {other:?}"),
            };
            json!({"kind":kind, "name":p.name})
        })
        .collect();
    let shared: Vec<_> = module
        .extern_shared
        .iter()
        .chain(&entry.shared)
        .map(|sm| {
            json!({"name":sm.name, "is_extern":sm.is_extern, "align":sm.align,
               "elem_kind":sm.elem_type, "elem_bytes":if sm.elem_type == "b64" { 8 } else { 1 },
               "count":sm.count.unwrap_or(0)})
        })
        .collect();
    let mut regs = json!({"p":0,"h":0,"r":0,"rd":0,"f":0});
    for reg in &entry.regs {
        regs[reg.prefix.trim_start_matches('%')] = json!(reg.count.unwrap());
    }
    let wire = json!({"format":"vkir-1", "entry":entry.name, "target_sm":module.target.to_string(),
                      "maxnreg":entry.maxnreg, "params":params, "shared":shared, "regs":regs, "body":[]});
    let ir = parse_vkir_json(&wire.to_string()).unwrap();
    assert_eq!(serde_json::to_value(&ir).unwrap(), wire);
    assert_eq!(
        OpSpec::from_json_str(&serde_json::to_string(&spec).unwrap()).unwrap(),
        spec
    );
    assert_eq!(
        LaunchBinding::from_json_str(&serde_json::to_string(&launch).unwrap()).unwrap(),
        launch
    );
    (spec, launch, ir)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};
    use verikernel_spec_io::{
        MathOp, f64_to_dy_exact, f64_to_dy_round_down, lower_op_spec_to_core,
    };
    use verikernel_spec_model::{
        CoreDimBound, CoreDy, CoreOpKind, CoreParamKind, CoreTolerance, CoreValueRange, DType,
    };

    macro_rules! corpus {
        ($dir:literal) => {
            corpus_declarations(
                include_str!(concat!("../../corpus/", $dir, "/spec.json")),
                include_str!(concat!("../../corpus/", $dir, "/launch.json")),
                include_str!(concat!("../../corpus/", $dir, "/kernel.ptx")),
            )
        };
    }

    #[test]
    fn lower_launch_and_vkir_to_core_preserves_corpus_contracts() {
        for (spec, launch, ir) in [
            corpus!("sota_sm120a/tiled_gemm_bf16_mma"),
            corpus!("sota_sm90a/tiled_gemm_bf16_wgmma"),
        ] {
            let (op, abi, program, tables) =
                lower_launch_and_vkir_to_core(&spec, &launch, &ir).unwrap();
            assert_eq!(
                op.op,
                CoreOpKind::Contract {
                    lhs_buf: 0,
                    rhs_buf: 1,
                    out_buf: 2,
                    m_dim: 1,
                    n_dim: 2,
                    k_dim: 0,
                    transpose_rhs: true,
                    out_cast: Some(DType::BF16),
                }
            );
            assert_eq!(
                op.buffers[0].value_range,
                Some(CoreValueRange {
                    lo: CoreDy { m: -1, e: -1 },
                    hi: CoreDy { m: 1, e: -1 },
                })
            );
            assert_eq!(
                op.buffers[2].tolerance,
                Some(CoreTolerance {
                    abs_tol: f64_to_dy_round_down(0.01).unwrap(),
                    rel_tol: f64_to_dy_round_down(0.015).unwrap(),
                    scale_by_magnitude: true,
                })
            );
            assert_eq!(tables.dim_ids["K"], 0);
            assert_eq!(tables.buf_ids["b"], 1);
            assert_eq!(tables.region_ids["empty_mb"] as usize, ir.shared.len() - 1);
            assert_eq!(abi.shared_regions[0].align_bytes, ir.shared[0].align);
            assert_eq!(abi.shared_regions[0].count, 0);
            assert!(abi.shared_regions[0].is_extern);
            assert_eq!(abi.params[3].kind, CoreParamKind::ScalarDim { dim_id: 0 });
            assert_eq!(abi.grid[2], DimExpr::Const { val: 1 });
            assert_eq!(abi.target_arch, launch.parsed_target_arch().unwrap());
            assert_eq!(program.reg_r_count, ir.regs.r);
        }
    }

    #[test]
    fn lower_launch_and_vkir_to_core_preserves_gqa_and_map_declaration_order() {
        for (mut spec, launch, ir) in [
            corpus!("sota_sm120a/flash_attention_gqa_mma"),
            corpus!("sota_sm90a/flash_attention_gqa_wgmma"),
        ] {
            let (op, abi, _, tables) = lower_launch_and_vkir_to_core(&spec, &launch, &ir).unwrap();
            assert_eq!(
                op.op,
                CoreOpKind::CausalGqaAttention {
                    q_buf: 0,
                    k_buf: 1,
                    v_buf: 2,
                    out_buf: 3,
                    batch_dim: 0,
                    h_q_dim: 2,
                    gqa_group: 4,
                    seq_dim: 3,
                    head_dim: 1,
                    scale: f64_to_dy_exact(0.08838834764831843).unwrap(),
                    causal: true,
                    out_cast: None,
                }
            );
            assert_eq!(
                op.dims[1],
                CoreDimBound {
                    dim_id: 1,
                    min: 128,
                    max: 128,
                    multiple_of: 1
                }
            );
            assert_eq!(
                op.buffers[1].dims[1],
                DimExpr::DivConst {
                    dim_id: 2,
                    divisor: 4
                }
            );
            assert!(abi.grid.contains(&DimExpr::CdivConst {
                dim_id: 3,
                divisor: 128
            }));
            assert_eq!(abi.maxnreg, ir.maxnreg);
            assert_eq!(abi.tensor_maps.len(), 4);
            for (i, map) in abi.tensor_maps.iter().enumerate() {
                let id = i as u32;
                assert_eq!(tables.map_ids[&launch.arg_map[i]], id);
                assert_eq!(abi.params[i].kind, CoreParamKind::TensorMap { map_id: id });
                assert_eq!((map.map_id, map.buf_id), (id, id));
                assert_eq!(map.box_dims, [64, 64, 1, 1]);
                assert_eq!(map.elem_strides, [1; 4]);
                assert_eq!(map.swizzle, SwizzleKind::Xor128B);
                assert!(map.oob_zero);
            }
            if let MathOp::Attention { causal, .. } = &mut spec.math[0] {
                *causal = false;
            }
            assert!(matches!(
                lower_op_spec_to_core(&spec).unwrap().0.op,
                CoreOpKind::CausalGqaAttention { causal: false, .. }
            ));
            if let MathOp::Attention { swa_window, .. } = &mut spec.math[0] {
                *swa_window = Some(32);
            }
            assert!(lower_op_spec_to_core(&spec).is_err());
        }
    }

    fn pointwise() -> (OpSpec, LaunchBinding, Value) {
        let spec = OpSpec::from_json_str(r#"{
            "op_name":"scaled_sum", "dims":{"L":{"min":1,"max":4096}},
            "params":[{"kind":"buffer","name":"x","dtype":"f32","shape":["L"],"access":"in"},
                      {"kind":"scalar","name":"n","dtype":"u32","binds_dim":"L"},
                      {"kind":"buffer","name":"y","dtype":"f32","shape":["L"],"access":"in"},
                      {"kind":"buffer","name":"z","dtype":"f32","shape":["L"],"access":"out"}],
            "numerics":{"mode":"exact_algebraic","min_acc_dtype":"f32","tolerance":{"abs_tol":0.125}},
            "math":[{"op":"pointwise","out":"sum","func":"add","inputs":["x","y"]},
                    {"op":"pointwise","out":"z","func":"scale","inputs":["sum"],"const_f64":-0.75}]
        }"#).unwrap();
        let launch = LaunchBinding::from_json_str(r#"{
            "entry":"scaled_sum","target_sm":"sm_90","block":[32,1,1],"grid":["cdiv(L, 32)","1","1"],
            "arg_map":["x","y","z","n"]
        }"#).unwrap();
        let ir = json!({
            "format":"vkir-1", "entry":"scaled_sum", "target_sm":"sm_90", "maxnreg":null,
            "params":[{"name":"x","kind":"u64"},{"name":"y","kind":"u64"},
                      {"name":"z","kind":"u64"},{"name":"n","kind":"u32"}],
            "shared":[], "regs":{"p":2,"h":0,"r":8,"rd":3,"f":4},
            "body":[
                {"stmt":"inst","site_id":10,"inst":{"op":"load_param_u32","dst_r":2,"param_id":3}},
                {"stmt":"inst","site_id":11,"inst":{"op":"setp_u32","cmp":"lt","dst_p":0,"lhs_r":1,"rhs_u32":{"reg":2}}},
                {"stmt":"if","site_id":12,"cond":0,"then_body":[
                    {"stmt":"while_lt_u32","site_id":13,"iv":1,"limit":2,"step":4,"cond_pred":1,
                     "loop_state_u32":[1,5],"loop_state_f32":[3],"body":[
                         {"stmt":"inst","site_id":14,"inst":{"op":"mov_f32","dst_f":3,"src_f32":{"bits":4294967295u32}}}
                     ]}], "else_body":[]}
            ]
        });
        (spec, launch, ir)
    }

    #[test]
    fn lower_op_spec_to_core_tightens_decimal_tolerances_and_encloses_ranges() {
        // Compare these fractional dyadics to exact decimals by cross multiplication.
        // Converting back to f64 would hide the rounding error under test.
        fn dy_to_rat(d: CoreDy) -> (i128, i128) {
            assert!((-100..=0).contains(&d.e));
            (d.m, 1_i128 << -d.e)
        }

        let mut raw = serde_json::to_value(pointwise().0).unwrap();
        for (tol, cents, extent, tenths) in [
            (0.01, 1, 0.5, 5),
            (0.05, 5, 0.1, 1),
            // The nearest binary64 value for 0.3 falls inside the interval.
            (0.01, 1, 0.3, 3),
        ] {
            raw["numerics"]["tolerance"] = json!({"abs_tol":tol,"rel_tol":tol});
            raw["params"][0]["value_range"] = json!({"min":-extent,"max":extent});
            let spec = OpSpec::from_json_str(&raw.to_string()).unwrap();
            let (op, _) = lower_op_spec_to_core(&spec).unwrap();
            let t = op.buffers[2].tolerance.unwrap();
            for bound in [t.abs_tol, t.rel_tol] {
                let (num, den) = dy_to_rat(bound);
                assert!(num > 0 && num * 100 <= cents * den, "{bound:?} vs {tol}");
            }
            let range = op.buffers[0].value_range.unwrap();
            let (lo, lo_den) = dy_to_rat(range.lo);
            let (hi, hi_den) = dy_to_rat(range.hi);
            assert!(lo * 10 <= -tenths * lo_den, "{range:?} vs -{extent}");
            assert!(hi * 10 >= tenths * hi_den, "{range:?} vs {extent}");
        }
    }

    #[test]
    fn lower_op_spec_to_core_uses_admissible_dimension_endpoints() {
        let (mut spec, _, _) = pointwise();
        let bound = spec.dims.get_mut("L").unwrap();
        bound.max = Some(130);
        bound.multiple_of = Some(64);
        let (op, _) = lower_op_spec_to_core(&spec).unwrap();
        assert_eq!(
            op.dims,
            [CoreDimBound {
                dim_id: 0,
                min: 64,
                max: 128,
                multiple_of: 64,
            }]
        );
    }

    #[test]
    fn lower_launch_and_vkir_to_core_binds_names_or_positions_without_renaming_symbols() {
        let (spec, mut launch, wire) = pointwise();
        let mut ir = parse_vkir_json(&wire.to_string()).unwrap();
        ir.params.swap(0, 1);
        let (_, positional, _, _) = lower_launch_and_vkir_to_core(&spec, &launch, &ir).unwrap();
        assert_eq!(positional.params[0].name, b"y");
        assert_eq!(positional.params[0].kind, CoreParamKind::Ptr { buf_id: 0 });
        launch.arg_map.pop();
        assert!(lower_launch_and_vkir_to_core(&spec, &launch, &ir).is_err());
        launch.arg_map.clear();
        let (_, named, _, _) = lower_launch_and_vkir_to_core(&spec, &launch, &ir).unwrap();
        assert_eq!(named.params[0].name, b"y");
        assert_eq!(named.params[0].kind, CoreParamKind::Ptr { buf_id: 1 });
        assert_eq!(named.params[3].kind, CoreParamKind::ScalarDim { dim_id: 0 });
    }

    #[test]
    fn lower_launch_and_vkir_to_core_keeps_tensor_map_ids_logical() {
        let (spec, mut launch, mut ir) = corpus!("sota_sm120a/tiled_gemm_bf16_mma");
        let targets = std::mem::take(&mut launch.arg_map);
        let (_, named, _, tables) = lower_launch_and_vkir_to_core(&spec, &launch, &ir).unwrap();
        launch.arg_map = targets;
        ir.params[0].name = "descriptor".into();
        ir.params[3].name = "extent".into();
        let (_, mapped, _, mapped_tables) =
            lower_launch_and_vkir_to_core(&spec, &launch, &ir).unwrap();
        assert_eq!(mapped_tables.map_ids, tables.map_ids);
        assert_eq!(mapped.tensor_maps, named.tensor_maps);
        assert_eq!(mapped.params[0].name, b"descriptor");
        assert_eq!(
            mapped.params[0].kind,
            CoreParamKind::TensorMap { map_id: 0 }
        );
        assert_eq!(mapped.params[3].name, b"extent");
        assert_eq!(
            mapped.params[3].kind,
            CoreParamKind::ScalarDim { dim_id: 0 }
        );
    }

    #[test]
    fn lower_launch_and_vkir_to_core_charges_external_shared_alignment_padding() {
        let (spec, mut launch, ir) = corpus!("sota_sm120a/tiled_gemm_bf16_mma");
        launch.max_smem_limit = 1024 + launch.dynamic_smem_bytes;
        let (_, abi, _, _) = lower_launch_and_vkir_to_core(&spec, &launch, &ir).unwrap();
        assert_eq!(abi.static_smem_bytes, 32);
        launch.max_smem_limit -= 1;
        assert!(
            lower_launch_and_vkir_to_core(&spec, &launch, &ir)
                .unwrap_err()
                .contains("shared footprint")
        );
        launch.max_smem_limit = u32::MAX;
        launch.dynamic_smem_bytes = u32::MAX - launch.static_smem_bytes;
        assert!(
            lower_launch_and_vkir_to_core(&spec, &launch, &ir)
                .unwrap_err()
                .contains("exceeds u32")
        );
    }

    #[test]
    fn lower_op_spec_to_core_recognizes_only_the_exact_scale_add_chain() {
        let (mut spec, launch, wire) = pointwise();
        let ir = parse_vkir_json(&wire.to_string()).unwrap();
        assert_eq!(serde_json::to_value(&ir).unwrap(), wire);
        let (op, abi, program, _) = lower_launch_and_vkir_to_core(&spec, &launch, &ir).unwrap();
        assert_eq!(
            op.op,
            CoreOpKind::ElementwiseScaleAdd {
                in_a_buf: 0,
                in_b_buf: Some(1),
                out_buf: 2,
                len_dim: 0,
                scale: CoreDy { m: -3, e: -2 },
                out_cast: None,
            }
        );
        assert!(op.buffers[0].tolerance.is_none());
        assert_eq!(
            op.buffers[2].tolerance.unwrap().abs_tol,
            CoreDy { m: 1, e: -3 }
        );
        assert_eq!(abi.params[2].kind, CoreParamKind::Ptr { buf_id: 2 });
        assert_eq!(abi.params[3].kind, CoreParamKind::ScalarDim { dim_id: 0 });
        assert_eq!(
            program.body[1],
            KernelStmt::Inst {
                site_id: 11,
                inst: KernelInst::SetpU32 {
                    dst_p: Pred { id: 0 },
                    op: CmpOp::Lt,
                    lhs_r: Reg32 { id: 1 },
                    rhs_u32: U32Operand::Reg {
                        reg: Reg32 { id: 2 }
                    },
                }
            }
        );
        let KernelStmt::If { then_body, .. } = &program.body[2] else {
            panic!("missing branch")
        };
        let KernelStmt::WhileLtU32 {
            loop_state_u32,
            loop_state_f32,
            body,
            ..
        } = &then_body[0]
        else {
            panic!("missing loop")
        };
        assert_eq!(*loop_state_u32, [Reg32 { id: 1 }, Reg32 { id: 5 }]);
        assert_eq!(*loop_state_f32, [RegF32 { id: 3 }]);
        assert_eq!(
            body[0],
            KernelStmt::Inst {
                site_id: 14,
                inst: KernelInst::MovF32 {
                    dst_f: RegF32 { id: 3 },
                    src_f32: F32Operand::Bits { bits: u32::MAX },
                }
            }
        );
        if let MathOp::Pointwise { inputs, .. } = &mut spec.math[1] {
            inputs[0] = "x".into();
        }
        assert!(lower_op_spec_to_core(&spec).is_err());
        spec.math.remove(0);
        assert!(matches!(
            lower_op_spec_to_core(&spec).unwrap().0.op,
            CoreOpKind::ElementwiseScaleAdd { in_b_buf: None, .. }
        ));
    }

    #[test]
    fn parse_vkir_json_preserves_matrix_and_synchronization_operands() {
        let (_, _, mut wire) = pointwise();
        let insts = [
            json!({"op":"read_special","dst_r":0,"reg":"ncta_id_y"}),
            json!({"op":"setp_u32","dst_p":0,"cmp":"ge","lhs_r":1,"rhs_u32":{"reg":2}}),
            json!({"op":"tma_load_g2s","map_id":1,"desc_rd":2,"dst_smem":3,"coords":[4,5],"mbar":{"static_region":6}}),
            json!({"op":"tma_store_s2g","map_id":7,"desc_rd":8,"src_smem":9,"coords":[1,2]}),
            json!({"op":"mbarrier_wait_parity","target":{"addr_reg":1},"parity":{"imm":0},"pred":1}),
            json!({"op":"ld_matrix_x4_b16","dst_r4":[1,2,3,4],"addr_r":0,"trans":true}),
            json!({"op":"mma_sync_bf16_m16n8k16","d_f4":[1,2,3,4],"a_r4":[5,6,7,8],"b_r2":[9,10],"c_f4":[11,12,13,14]}),
            json!({"op":"wgmma_mma_async_rs_bf16","d_regs":[1,2,3],"a_r4":[4,5,6,7],"desc_b":1,"n_dim":8,"scale_d":true,"trans_b":false}),
            json!({"op":"set_max_n_reg","regs":168,"is_inc":true}),
            json!({"op":"cvt_rn_bf16x2_f32","dst_r":1,"hi_f":2,"lo_f":3}),
            json!({"op":"or_b64_imm","dst_rd":0,"src_rd":1,"imm64":u64::MAX}),
            json!({"op":"bar_sync"}),
        ];
        wire["body"] = Value::Array(
            insts
                .iter()
                .enumerate()
                .map(|(i, inst)| json!({"stmt":"inst","site_id":i,"inst":inst}))
                .collect(),
        );
        let ir = parse_vkir_json(&wire.to_string()).unwrap();
        assert_eq!(serde_json::to_value(&ir).unwrap(), wire);
        let body: Vec<KernelStmt> = ir.body.convert();
        assert_eq!(
            body[2],
            KernelStmt::Inst {
                site_id: 2,
                inst: KernelInst::TmaLoadG2S {
                    map_id: 1,
                    desc_rd: Reg64 { id: 2 },
                    dst_smem: Reg32 { id: 3 },
                    coords: vec![Reg32 { id: 4 }, Reg32 { id: 5 }],
                    mbar: MbarTarget::StaticRegion { region_id: 6 },
                }
            }
        );
        assert!(matches!(
            body[4],
            KernelStmt::Inst {
                inst: KernelInst::MbarrierWaitParity {
                    target: MbarTarget::AddrReg {
                        addr: Reg32 { id: 1 }
                    },
                    parity: ParityOperand::Imm { val: 0 },
                    ..
                },
                ..
            }
        ));
        assert!(matches!(
            body[6],
            KernelStmt::Inst {
                inst: KernelInst::MmaSyncBf16M16N8K16 {
                    b_r2: [Reg32 { id: 9 }, Reg32 { id: 10 }],
                    ..
                },
                ..
            }
        ));
        assert_eq!(
            body[11],
            KernelStmt::Inst {
                site_id: 11,
                inst: KernelInst::BarSync
            }
        );
    }

    #[test]
    fn proof_witness_json_round_trips_all_families_and_rejects_unknown_fields() {
        let slice = json!({"smem_region_id":3,"base_offset":4,"stage_stride":4096,"tile_bytes":1024,
            "map_id":1,"buf_id":2,"swizzle":"xor128b","role":"contract_lhs","logical_rows":8,
            "logical_cols":64,"row_offset_in_cta":16,"col_offset_in_cta":32});
        let ring = json!({"full_mb_region":1,"empty_mb_region":2,"n_stages":3,"consumer_threads":128,
                          "stage_tx_bytes":1024,"slices":[slice]});
        let partition = json!({"out_buf_id":2,"axes":[{
            "dim_expr":{"kind":"div_const","dim_id":1,"divisor":4},"cta_axis":0,"reversed_cta":true,
            "tile_size":64,"sub_tiles":2,"sub_tile_order":[1,0],"sub_tile_inverse":[1,0]}]});
        for wire in [
            json!({"kind":"elementwise","items_per_thread":2,"partition":partition}),
            json!({"kind":"gemm","tile_m":64,"tile_n":128,"tile_k":32,"producer_wg":1,
                "consumer_wgs":[0],"ring":ring,"uses_wgmma":true,"acc_bindings":[{
                    "m_tile_idx":0,"n_tile_idx":2,"regs":[4,3,2,1]}],"epilogue_partition":partition}),
            json!({"kind":"attention","tile_q":128,"tile_kv":64,"head_dim":128,"gqa_group":4,
                "producer_wg":1,"consumer_wgs":[0,2],"q_mb_region":3,"q_tx_bytes":2048,
                "q_slices":[slice],"kv_ring":ring,"uses_wgmma":false,"reverse_q_cta_z":true,
                "scale_in_log2_domain":true,"causal_mask_neg_bits":u32::MAX,"neg_init_bits":2,
                "row_states":[{"row_in_warp":1,"m_reg":2,"l_reg":3,"o_regs":[4,5]}],
                "epilogue_partition":partition}),
        ] {
            let parsed = parse_proof_json(&wire.to_string()).unwrap();
            let witness = witness_from_json(&parsed).unwrap();
            let encoded = witness_to_json(&witness);
            assert_eq!(serde_json::to_value(&encoded).unwrap(), wire);
            assert_eq!(witness_from_json(&encoded).unwrap(), witness);
            let mut invalid = wire;
            invalid["unknown"] = json!(true);
            assert!(parse_proof_json(&invalid.to_string()).is_err());
        }
        let mut invalid = json!({"kind":"elementwise","items_per_thread":1,"partition":partition});
        invalid["partition"]["axes"][0]["dim_expr"]["extra"] = json!(2);
        assert!(parse_proof_json(&invalid.to_string()).is_err());
    }

    #[test]
    fn parse_vkir_json_rejects_unsupported_opcodes() {
        let (_, _, mut wire) = pointwise();
        for op in [
            "max_u32",
            "setp_f32",
            "and_pred",
            "or_pred",
            "not_pred",
            "min_f32",
            "ld_shared_u32",
            "st_shared_u32",
            "ld_matrix_x2_b16",
            "st_matrix_x2_b16",
            "named_bar_sync",
            "return_if",
        ] {
            wire["body"][0]["inst"] = json!({"op":op});
            let err = parse_vkir_json(&wire.to_string()).unwrap_err();
            assert!(err.contains(&format!("unknown variant `{op}`")), "{err}");
        }
    }

    #[test]
    fn parse_vkir_json_rejects_unknown_missing_and_ambiguous_fields() {
        let (_, _, wire) = pointwise();
        for (path, replacement) in [
            ("/format", json!("unknown")),
            ("/target_sm", json!("sm_100a")),
            ("/params/0/kind", json!("ptr")),
            ("/regs/p", json!(-1)),
            ("/body/0/inst", json!({"op":"bar_sync","extra":1})),
            ("/body/0/inst", json!({"op":"invented"})),
            ("/body/1/inst/rhs_u32", json!({"imm":1,"reg":2})),
            ("/body/1/inst/rhs_u32", json!({"reg":{"id":1}})),
            ("/body/1/inst/cmp", json!("unsigned_less")),
        ] {
            let mut invalid = wire.clone();
            *invalid.pointer_mut(path).unwrap() = replacement;
            assert!(parse_vkir_json(&invalid.to_string()).is_err(), "{path}");
        }
        for path in [
            "",
            "/regs",
            "/params/1",
            "/body/2",
            "/body/2/then_body/0/body/0/inst",
        ] {
            let mut invalid = wire.clone();
            invalid.pointer_mut(path).unwrap()["unknown"] = json!(1);
            assert!(parse_vkir_json(&invalid.to_string()).is_err(), "{path}");
        }
        let mut missing = wire;
        missing.as_object_mut().unwrap().remove("maxnreg");
        assert!(parse_vkir_json(&missing.to_string()).is_err());
    }

    #[test]
    fn lower_launch_and_vkir_to_core_rejects_abi_and_layout_mismatches() {
        let (spec, mut launch, ir) = corpus!("sota_sm120a/tiled_gemm_bf16_mma");
        for change in [
            (|v: &mut VkirProgramJson| v.entry.push_str("_other")) as fn(&mut VkirProgramJson),
            |v| v.target_sm = "sm_90".into(),
            |v| v.params[0].name = v.params[1].name.clone(),
            |v| v.params[0].kind = ParamKindJson::U64,
            |v| v.params.clear(),
            |v| v.shared[0].count = 1,
            |v| v.shared[1].align = 7,
            |v| v.shared[1].elem_bytes = 4,
            |v| v.shared[1].count = u32::MAX,
            |v| v.shared[2].name = v.shared[1].name.clone(),
        ] {
            let mut invalid = ir.clone();
            change(&mut invalid);
            assert!(lower_launch_and_vkir_to_core(&spec, &launch, &invalid).is_err());
        }
        launch.cuda_minor_version = 1;
        assert!(lower_launch_and_vkir_to_core(&spec, &launch, &ir).is_err());
        launch.cuda_minor_version = 0;
        launch.static_smem_bytes += 1;
        assert!(lower_launch_and_vkir_to_core(&spec, &launch, &ir).is_err());
        launch.static_smem_bytes -= 1;
        launch.grid[0] = "M * N".into();
        assert!(lower_launch_and_vkir_to_core(&spec, &launch, &ir).is_err());
    }
}
