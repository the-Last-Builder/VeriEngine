//! Human-audited canonical PTX 8.7 ASCII byte encoding specification.
//!
//! Read `spec_encode_ptx_module` from the outside in: declarations, the flat
//! body in order, then the closing brace and newline. `+` concatenates byte
//! sequences; `@` takes a sequence view, with no implicit separator or NUL.
//! Check operand order, widths and qualifiers in `spec_encode_inst` against the
//! PTX ISA. `encode_ptx` in `verikernel_format::emit` proves agreement with this table
//! on success, not that the table is accepted by an assembler.
//!
//! The encoder consumes the flat module, not a simulation trace. A branch arm
//! appears in the bytes even if never taken. Neither a simulator run nor byte
//! equality establishes how a device executes the text.
use crate::ir::*;
use crate::launch::{
    CmpOp, CoreLaunch, CoreParamDecl, CoreParamKind, CoreSharedDecl, SharedElemKind, TargetArch,
};
use vstd::prelude::*;

verus! {

// Both lookups select the first matching id in declaration order. An id is
// not a vector subscript here. The name helpers below return empty bytes on
// a miss; they do not report an error or prove the reference is valid.
pub open spec fn spec_find_param_decl(l: &CoreLaunch, param_id: u32) -> Option<CoreParamDecl> {
    spec_find_param_rec(l.params@, param_id, 0)
}

pub open spec fn spec_find_param_rec(params: Seq<CoreParamDecl>, param_id: u32, idx: int) -> Option<
    CoreParamDecl,
>
    decreases params.len() - idx,
{
    if idx < 0 || idx >= params.len() {
        None
    } else if params[idx].param_id == param_id {
        Some(params[idx])
    } else {
        spec_find_param_rec(params, param_id, idx + 1)
    }
}

pub open spec fn spec_find_shared_decl(l: &CoreLaunch, region_id: u32) -> Option<CoreSharedDecl> {
    spec_find_shared_rec(l.shared_regions@, region_id, 0)
}

pub open spec fn spec_find_shared_rec(
    regions: Seq<CoreSharedDecl>,
    region_id: u32,
    idx: int,
) -> Option<CoreSharedDecl>
    decreases regions.len() - idx,
{
    if idx < 0 || idx >= regions.len() {
        None
    } else if regions[idx].region_id == region_id {
        Some(regions[idx])
    } else {
        spec_find_shared_rec(regions, region_id, idx + 1)
    }
}

pub open spec fn spec_encode_u64_dec(v: u64) -> Seq<u8>
    decreases v,
{
    let head = if v < 10 {
        Seq::empty()
    } else {
        spec_encode_u64_dec((v / 10) as u64)
    };
    head.push((b'0' + v % 10) as u8)
}

pub open spec fn spec_encode_u32_dec(v: u32) -> Seq<u8> {
    spec_encode_u64_dec(v as u64)
}

// Unlike decimal, recurse on digit count even after the quotient reaches
// zero. This emits exactly the low `width` nibbles, most significant first.
// The 8- and 16-digit wrappers retain every bit of their input types.
pub open spec fn spec_encode_hex(v: u64, width: u32) -> Seq<u8>
    decreases width,
{
    if width == 0 {
        Seq::empty()
    } else {
        let digit = v % 16;
        let byte = if digit < 10 {
            b'0' + digit
        } else {
            b'a' + digit - 10
        };
        spec_encode_hex((v / 16) as u64, (width - 1) as u32).push(byte as u8)
    }
}

pub open spec fn spec_encode_hex8(v: u32) -> Seq<u8> {
    spec_encode_hex(v as u64, 8)
}

pub open spec fn spec_encode_hex16(v: u64) -> Seq<u8> {
    spec_encode_hex(v, 16)
}

pub open spec fn spec_header(arch: TargetArch) -> Seq<u8> {
    match arch {
        TargetArch::Sm90 => b".version 8.7\n.target sm_90\n.address_size 64\n"@,
        TargetArch::Sm90a => b".version 8.7\n.target sm_90a\n.address_size 64\n"@,
        TargetArch::Sm120 => b".version 8.7\n.target sm_120\n.address_size 64\n"@,
        TargetArch::Sm120a => b".version 8.7\n.target sm_120a\n.address_size 64\n"@,
    }
}

// For a valid prefix length n, filter without reordering. spec_encode_decls
// makes two passes: unsized external byte arrays before the entry and typed
// static arrays inside. Alignment is in bytes, static count in elements:
// an array of four .b64 elements has count 4, not 32.
pub open spec fn spec_encode_shared(l: CoreLaunch, external: bool, n: nat) -> Seq<u8>
    decreases n,
{
    if n == 0 || n > l.shared_regions@.len() {
        Seq::empty()
    } else {
        let pre = spec_encode_shared(l, external, (n - 1) as nat);
        let r = l.shared_regions@[n - 1];
        if r.is_extern != external {
            pre
        } else if external {
            pre + b".extern .shared .align "@ + spec_encode_u32_dec(r.align_bytes) + b" .b8 "@
                + r.name@ + b"[];\n"@
        } else {
            let kind = match r.elem_kind {
                SharedElemKind::B8 => b" .b8 "@,
                SharedElemKind::B64 => b" .b64 "@,
                SharedElemKind::F32 => b" .f32 "@,
                SharedElemKind::U32 => b" .u32 "@,
            };
            pre + b"    .shared .align "@ + spec_encode_u32_dec(r.align_bytes) + kind + r.name@
                + b"["@ + spec_encode_u32_dec(r.count) + b"];\n"@
        }
    }
}

// Emit the ordered launch signature, including unused parameters. A tensor
// map is a 128-byte object aligned to 64 bytes here; the 64-bit operand of
// LoadParamTensorMap is the register for its address, not the object itself.
pub open spec fn spec_encode_params(l: CoreLaunch, n: nat) -> Seq<u8>
    decreases n,
{
    if n == 0 || n > l.params@.len() {
        Seq::empty()
    } else {
        let pre = spec_encode_params(l, (n - 1) as nat);
        let pre = if n == 1 {
            pre
        } else {
            pre + b", "@
        };
        let p = l.params@[n - 1];
        match p.kind {
            CoreParamKind::Ptr { .. } => pre + b".param .u64 "@ + p.name@,
            CoreParamKind::ScalarDim { .. } => pre + b".param .u32 "@ + p.name@,
            CoreParamKind::TensorMap { .. } => pre + b".param .align 64 .b8 "@ + p.name@
                + b"[128]"@,
        }
    }
}

pub open spec fn spec_encode_registers(decl: Seq<u8>, count: u32) -> Seq<u8> {
    if count == 0 {
        Seq::empty()
    } else {
        b"    .reg ."@ + decl + spec_encode_u32_dec(count) + b">;\n"@
    }
}

// The flat module carries the entry name, target and optional register limit.
// machine::spec_ast_refines_program ties them to the same launch that supplies
// the parameters and shared declarations. This formatter does not check that tie.
pub open spec fn spec_encode_entry(l: CoreLaunch, ast: VerifiedPtxModule) -> Seq<u8> {
    let signature = b".visible .entry "@ + ast.entry_name@ + b"("@ + spec_encode_params(
        l,
        l.params@.len(),
    ) + b")\n"@;
    let entry = match ast.maxnreg {
        Some(max) => signature + b".maxnreg "@ + spec_encode_u32_dec(max) + b"\n"@,
        None => signature,
    };
    entry + b"{\n"@ + spec_encode_registers(b"pred %p<"@, ast.reg_p) + spec_encode_registers(
        b"b16 %h<"@,
        ast.reg_h,
    ) + spec_encode_registers(b"b32 %r<"@, ast.reg_r) + spec_encode_registers(
        b"b64 %rd<"@,
        ast.reg_rd,
    ) + spec_encode_registers(b"f32 %f<"@, ast.reg_f)
}

pub open spec fn spec_encode_decls(l: CoreLaunch, ast: VerifiedPtxModule) -> Seq<u8> {
    spec_header(ast.target_arch) + spec_encode_shared(l, true, l.shared_regions@.len())
        + spec_encode_entry(l, ast) + spec_encode_shared(l, false, l.shared_regions@.len())
}

// Emit positions in the supplied order, including repeated ids. Sorting a
// fragment would change which cells it names. spec_words and spec_floats
// supply the closing brace; the base case here supplies the opening one.
pub open spec fn spec_encode_reg_list(prefix: Seq<u8>, ids: Seq<u32>, n: nat) -> Seq<u8>
    decreases n,
{
    if n == 0 || n > ids.len() {
        b"{"@
    } else {
        let pre = spec_encode_reg_list(prefix, ids, (n - 1) as nat);
        let pre = if n == 1 {
            pre
        } else {
            pre + b", "@
        };
        pre + prefix + spec_encode_u32_dec(ids[n - 1])
    }
}

pub open spec fn spec_words(regs: Seq<Reg32>) -> Seq<u8> {
    spec_encode_reg_list(b"%r"@, regs.map_values(|r: Reg32| r.id), regs.len()) + b"}"@
}

pub open spec fn spec_floats(regs: Seq<RegF32>) -> Seq<u8> {
    spec_encode_reg_list(b"%f"@, regs.map_values(|r: RegF32| r.id), regs.len()) + b"}"@
}

pub open spec fn spec_r(reg: Reg32) -> Seq<u8> {
    b"%r"@ + spec_encode_u32_dec(reg.id)
}

pub open spec fn spec_rd(reg: Reg64) -> Seq<u8> {
    b"%rd"@ + spec_encode_u32_dec(reg.id)
}

pub open spec fn spec_h(reg: Reg16) -> Seq<u8> {
    b"%h"@ + spec_encode_u32_dec(reg.id)
}

pub open spec fn spec_f(reg: RegF32) -> Seq<u8> {
    b"%f"@ + spec_encode_u32_dec(reg.id)
}

pub open spec fn spec_p(reg: Pred) -> Seq<u8> {
    b"%p"@ + spec_encode_u32_dec(reg.id)
}

pub open spec fn spec_uint(src: U32Operand) -> Seq<u8> {
    match src {
        U32Operand::Reg { reg } => spec_r(reg),
        U32Operand::Imm { val } => spec_encode_u32_dec(val),
    }
}

// The 0f prefix introduces raw F32 bits. Negative zero becomes 0f80000000,
// distinct from 0f00000000, without a decimal conversion or finiteness check.
pub open spec fn spec_float(src: F32Operand) -> Seq<u8> {
    match src {
        F32Operand::Reg { reg } => spec_f(reg),
        F32Operand::Bits { bits } | F32Operand::Rounded { bits, .. } => b"0f"@ + spec_encode_hex8(
            bits,
        ),
    }
}

pub open spec fn spec_flag(flag: bool) -> Seq<u8> {
    if flag {
        b"1"@
    } else {
        b"0"@
    }
}

pub open spec fn spec_pointer(reg: Reg64) -> Seq<u8> {
    b"[%rd"@ + spec_encode_u32_dec(reg.id) + b"]"@
}

pub open spec fn spec_shared(reg: Reg32) -> Seq<u8> {
    b"[%r"@ + spec_encode_u32_dec(reg.id) + b"]"@
}

pub open spec fn spec_special(reg: SpecialReg) -> Seq<u8> {
    match reg {
        SpecialReg::TidX => b"%tid.x"@,
        SpecialReg::TidY => b"%tid.y"@,
        SpecialReg::TidZ => b"%tid.z"@,
        SpecialReg::LaneId => b"%laneid"@,
        SpecialReg::CtaIdX => b"%ctaid.x"@,
        SpecialReg::CtaIdY => b"%ctaid.y"@,
        SpecialReg::CtaIdZ => b"%ctaid.z"@,
        SpecialReg::NCtaIdX => b"%nctaid.x"@,
        SpecialReg::NCtaIdY => b"%nctaid.y"@,
        SpecialReg::NCtaIdZ => b"%nctaid.z"@,
    }
}

// ld.param reads through a bracketed name; cvta.param takes the symbol
// itself. Names are copied verbatim, so symbol validation belongs upstream.
pub open spec fn spec_param_name(l: CoreLaunch, id: u32, bracketed: bool) -> Seq<u8> {
    match spec_find_param_decl(&l, id) {
        Some(p) => if bracketed {
            b"["@ + p.name@ + b"]"@
        } else {
            p.name@
        },
        None => Seq::empty(),
    }
}

pub open spec fn spec_region_name(l: CoreLaunch, id: u32) -> Seq<u8> {
    match spec_find_shared_decl(&l, id) {
        Some(r) => r.name@,
        None => Seq::empty(),
    }
}

pub open spec fn spec_barrier(l: CoreLaunch, target: MbarTarget) -> Seq<u8> {
    let addr = match target {
        MbarTarget::StaticRegion { region_id } => spec_region_name(l, region_id),
        MbarTarget::AddrReg { addr } => spec_r(addr),
    };
    b"["@ + addr + b"]"@
}

pub open spec fn spec_parity(parity: ParityOperand) -> Seq<u8> {
    match parity {
        ParityOperand::Reg { reg } => spec_r(reg),
        ParityOperand::Imm { val } => spec_encode_u32_dec(val),
    }
}

pub open spec fn spec_tensor(desc: Reg64, coords: Seq<Reg32>) -> Seq<u8> {
    b"[%rd"@ + spec_encode_u32_dec(desc.id) + b", "@ + spec_words(coords) + b"]"@
}

pub open spec fn spec_compare(cmp: CmpOp) -> Seq<u8> {
    b"setp."@ + match cmp {
        CmpOp::Eq => b"eq"@,
        CmpOp::Ne => b"ne"@,
        CmpOp::Lt => b"lt"@,
        CmpOp::Le => b"le"@,
        CmpOp::Gt => b"gt"@,
        CmpOp::Ge => b"ge"@,
    }
}

pub open spec fn spec_two_operands(op: Seq<u8>, a: Seq<u8>, b: Seq<u8>) -> Seq<u8> {
    op + b" "@ + a + b", "@ + b
}

pub open spec fn spec_three_operands(op: Seq<u8>, a: Seq<u8>, b: Seq<u8>, c: Seq<u8>) -> Seq<u8> {
    spec_two_operands(op, a, b) + b", "@ + c
}

pub open spec fn spec_matrix(load: bool, trans: bool, regs: Seq<Reg32>, addr: Reg32) -> Seq<u8> {
    let op = if load {
        b"ldmatrix"@
    } else {
        b"stmatrix"@
    };
    let op = op + b".sync.aligned.m8n8.x"@ + spec_encode_u64_dec(regs.len() as u64);
    let op = if trans {
        op + b".trans"@
    } else {
        op
    };
    if load {
        op + spec_two_operands(b".shared.b16"@, spec_words(regs), spec_shared(addr))
    } else {
        op + spec_two_operands(b".shared.b16"@, spec_shared(addr), spec_words(regs))
    }
}

// Branches and label definitions share this spelling. The special spelling
// for zero does not emit a return: module lowering allocates from 1 and
// appends a separate Ret, with no implicit L_DONE definition.
pub open spec fn spec_label(id: u32) -> Seq<u8> {
    if id == 0 {
        b"L_DONE"@
    } else {
        b"L_"@ + spec_encode_u32_dec(id)
    }
}

proof fn lemma_decimal_digits(v: u64)
    ensures
        spec_encode_u64_dec(v).len() > 0,
        v > 0 ==> spec_encode_u64_dec(v)[0] != b'0',
        forall|i: int|
            0 <= i < spec_encode_u64_dec(v).len() ==> b'0' <= #[trigger] spec_encode_u64_dec(v)[i]
                <= b'9',
    decreases v,
{
    if v >= 10 {
        lemma_decimal_digits((v / 10) as u64);
    }
    let s = spec_encode_u64_dec(v);
    assert forall|i: int| 0 <= i < s.len() implies b'0' <= #[trigger] s[i] <= b'9' by {
        if i < s.len() - 1 {
            assert(s[i] == spec_encode_u64_dec((v / 10) as u64)[i]);
        }
    }
}

// Equal last digits give equal remainders; the remaining prefixes encode the quotients.
proof fn lemma_decimal_injective(a: u64, b: u64)
    requires
        spec_encode_u64_dec(a) == spec_encode_u64_dec(b),
    ensures
        a == b,
    decreases a,
{
    let s = spec_encode_u64_dec(a);
    assert(s[s.len() - 1] == b'0' + a % 10);
    assert(s[s.len() - 1] == b'0' + b % 10);
    let x = (a / 10) as u64;
    let y = (b / 10) as u64;
    if a >= 10 && b >= 10 {
        assert(s.drop_last() =~= spec_encode_u64_dec(x));
        assert(s.drop_last() =~= spec_encode_u64_dec(y));
        lemma_decimal_injective(x, y);
    } else if a >= 10 {
        lemma_decimal_digits(x);
    } else if b >= 10 {
        lemma_decimal_digits(y);
    }
}

pub proof fn lemma_label_form(id: u32)
    ensures
        id == 0 ==> spec_label(id) == b"L_DONE"@,
        id != 0 ==> {
            let s = spec_label(id);
            &&& s.len() >= 3 && s[0] == b'L' && s[1] == b'_' && s[2] != b'0'
            &&& forall|i: int| 2 <= i < s.len() ==> b'0' <= #[trigger] s[i] <= b'9'
        },
{
    if id != 0 {
        lemma_decimal_digits(id as u64);
        let s = spec_label(id);
        reveal_byteslit(b"L_");
        assert(s[2] == spec_encode_u32_dec(id)[0]);
        assert forall|i: int| 2 <= i < s.len() implies b'0' <= #[trigger] s[i] <= b'9' by {
            assert(s[i] == spec_encode_u32_dec(id)[i - 2]);
        }
    }
}

pub proof fn lemma_label_injective(a: u32, b: u32)
    ensures
        spec_label(a) == spec_label(b) <==> a == b,
{
    if spec_label(a) == spec_label(b) {
        if a == 0 || b == 0 {
            reveal_byteslit(b"L_DONE");
            lemma_label_form(a);
            lemma_label_form(b);
            assert(spec_label(a)[2] == spec_label(b)[2]);
        } else {
            b"L_"@.lemma_concat_injective(spec_encode_u32_dec(a), spec_encode_u32_dec(b));
            lemma_decimal_injective(a as u64, b as u64);
        }
    }
}

/// The printed token is defined at exactly this line, not just by some matching ID.
pub open spec fn spec_only_label_at(lines: Seq<FlatPtxLine>, name: Seq<u8>, j: int) -> bool {
    &&& 0 <= j < lines.len()
    &&& forall|k: int|
        0 <= k < lines.len() ==> (k == j <==> match #[trigger] lines[k] {
            FlatPtxLine::Label { id } => spec_label(id) == name,
            _ => false,
        })
}

pub open spec fn spec_unique_printed_target(lines: Seq<FlatPtxLine>, name: Seq<u8>) -> bool {
    exists|j: int| #[trigger] spec_only_label_at(lines, name, j)
}

pub open spec fn spec_printed_labels_unique_and_scoped(lines: Seq<FlatPtxLine>) -> bool {
    forall|i: int|
        0 <= i < lines.len() ==> match #[trigger] lines[i] {
            FlatPtxLine::Label { id } => spec_only_label_at(lines, spec_label(id), i),
            FlatPtxLine::Branch { target_label }
            | FlatPtxLine::BranchIf { target_label, .. } => spec_unique_printed_target(
                lines,
                spec_label(target_label),
            ),
            _ => true,
        }
}

pub open spec fn spec_branch_if(pred: Pred, negated: bool, id: u32) -> Seq<u8> {
    let guard = if negated {
        b"@"@ + b"!"@
    } else {
        b"@"@
    };
    guard + spec_p(pred) + b" bra "@ + spec_label(id)
}

/// Instruction bytes exclude the outer indentation and final semicolon/newline.
/// The opaque attribute keeps this table out of proofs until explicitly revealed;
/// the cases below still define the exact bytes, including internal line breaks.
#[verifier::opaque]
pub open spec fn spec_encode_inst(l: CoreLaunch, inst: KernelInst) -> Seq<u8> {
    match inst {
        KernelInst::LoadParamU32 { dst_r, param_id } => spec_two_operands(
            b"ld.param.u32"@,
            spec_r(dst_r),
            spec_param_name(l, param_id, true),
        ),
        KernelInst::LoadParamU64 { dst_rd, param_id } => spec_two_operands(
            b"ld.param.u64"@,
            spec_rd(dst_rd),
            spec_param_name(l, param_id, true),
        ),
        KernelInst::LoadParamTensorMap { dst_rd, param_id } => spec_two_operands(
            b"cvta.param.u64"@,
            spec_rd(dst_rd),
            spec_param_name(l, param_id, false),
        ),
        KernelInst::ReadSpecial { dst_r, reg } => spec_two_operands(
            b"mov.u32"@,
            spec_r(dst_r),
            spec_special(reg),
        ),
        KernelInst::MovU32 { dst_r, src_u32 } => spec_two_operands(
            b"mov.u32"@,
            spec_r(dst_r),
            spec_uint(src_u32),
        ),
        KernelInst::MovF32 { dst_f, src_f32 } => spec_two_operands(
            b"mov.f32"@,
            spec_f(dst_f),
            spec_float(src_f32),
        ),
        KernelInst::SmemBase { dst_r, region_id } => spec_two_operands(
            b"mov.u32"@,
            spec_r(dst_r),
            spec_region_name(l, region_id),
        ),
        KernelInst::AddU32 { dst_r, lhs_r, rhs_u32 } => spec_three_operands(
            b"add.u32"@,
            spec_r(dst_r),
            spec_r(lhs_r),
            spec_uint(rhs_u32),
        ),
        KernelInst::SubU32 { dst_r, lhs_r, rhs_u32 } => spec_three_operands(
            b"sub.u32"@,
            spec_r(dst_r),
            spec_r(lhs_r),
            spec_uint(rhs_u32),
        ),
        KernelInst::MulLoU32 { dst_r, lhs_r, rhs_u32 } => spec_three_operands(
            b"mul.lo.u32"@,
            spec_r(dst_r),
            spec_r(lhs_r),
            spec_uint(rhs_u32),
        ),
        KernelInst::MadLoU32 { dst_r, a_r, b_u32, c_r } => spec_three_operands(
            b"mad.lo.u32"@,
            spec_r(dst_r),
            spec_r(a_r),
            spec_uint(b_u32),
        ) + b", "@ + spec_r(c_r),
        KernelInst::MinU32 { dst_r, lhs_r, rhs_r } => spec_three_operands(
            b"min.u32"@,
            spec_r(dst_r),
            spec_r(lhs_r),
            spec_r(rhs_r),
        ),
        KernelInst::ShlB32 { dst_r, src_r, shift } => spec_three_operands(
            b"shl.b32"@,
            spec_r(dst_r),
            spec_r(src_r),
            spec_encode_u32_dec(shift),
        ),
        KernelInst::ShrU32 { dst_r, src_r, shift } => spec_three_operands(
            b"shr.u32"@,
            spec_r(dst_r),
            spec_r(src_r),
            spec_encode_u32_dec(shift),
        ),
        KernelInst::AndB32 { dst_r, src_r, mask } => spec_three_operands(
            b"and.b32"@,
            spec_r(dst_r),
            spec_r(src_r),
            spec_encode_u32_dec(mask),
        ),
        KernelInst::XorB32 { dst_r, lhs_r, rhs_u32 } => spec_three_operands(
            b"xor.b32"@,
            spec_r(dst_r),
            spec_r(lhs_r),
            spec_uint(rhs_u32),
        ),
        KernelInst::SelpU32 { dst_r, a_u32, b_u32, pred } => spec_three_operands(
            b"selp.u32"@,
            spec_r(dst_r),
            spec_uint(a_u32),
            spec_uint(b_u32),
        ) + b", "@ + spec_p(pred),
        KernelInst::CvtU64U32 { dst_rd, src_r } => spec_two_operands(
            b"cvt.u64.u32"@,
            spec_rd(dst_rd),
            spec_r(src_r),
        ),
        KernelInst::OrB64Imm { dst_rd, src_rd, imm64 } => spec_three_operands(
            b"or.b64"@,
            spec_rd(dst_rd),
            spec_rd(src_rd),
            b"0x"@ + spec_encode_hex16(imm64),
        ),
        KernelInst::AddU64 { dst_rd, lhs_rd, rhs_rd } => spec_three_operands(
            b"add.u64"@,
            spec_rd(dst_rd),
            spec_rd(lhs_rd),
            spec_rd(rhs_rd),
        ),
        KernelInst::AddU64Imm { dst_rd, lhs_rd, imm64 } => spec_three_operands(
            b"add.u64"@,
            spec_rd(dst_rd),
            spec_rd(lhs_rd),
            spec_encode_u64_dec(imm64),
        ),
        KernelInst::MulWideU32 { dst_rd, lhs_r, rhs_u32 } => spec_three_operands(
            b"mul.wide.u32"@,
            spec_rd(dst_rd),
            spec_r(lhs_r),
            spec_uint(rhs_u32),
        ),
        KernelInst::SetpU32 { dst_p, op, lhs_r, rhs_u32 } => spec_compare(op) + spec_three_operands(
            b".u32"@,
            spec_p(dst_p),
            spec_r(lhs_r),
            spec_uint(rhs_u32),
        ),
        // The .rn suffix is significant: separate operations in the scalar
        // model each round, whereas fma rounds the combined expression once.
        KernelInst::AddRnF32 { dst_f, lhs_f, rhs_f32 } => spec_three_operands(
            b"add.rn.f32"@,
            spec_f(dst_f),
            spec_f(lhs_f),
            spec_float(rhs_f32),
        ),
        KernelInst::SubRnF32 { dst_f, lhs_f, rhs_f } => spec_three_operands(
            b"sub.rn.f32"@,
            spec_f(dst_f),
            spec_f(lhs_f),
            spec_f(rhs_f),
        ),
        KernelInst::MulRnF32 { dst_f, lhs_f, rhs_f32 } => spec_three_operands(
            b"mul.rn.f32"@,
            spec_f(dst_f),
            spec_f(lhs_f),
            spec_float(rhs_f32),
        ),
        KernelInst::FmaRnF32 { dst_f, a_f, b_f, c_f } => spec_three_operands(
            b"fma.rn.f32"@,
            spec_f(dst_f),
            spec_f(a_f),
            spec_f(b_f),
        ) + b", "@ + spec_f(c_f),
        KernelInst::MaxF32 { dst_f, lhs_f, rhs_f } => spec_three_operands(
            b"max.f32"@,
            spec_f(dst_f),
            spec_f(lhs_f),
            spec_f(rhs_f),
        ),
        KernelInst::SelpF32 { dst_f, a_f32, b_f, pred } => spec_three_operands(
            b"selp.f32"@,
            spec_f(dst_f),
            spec_float(a_f32),
            spec_f(b_f),
        ) + b", "@ + spec_p(pred),
        KernelInst::Ex2ApproxF32 { dst_f, src_f, ftz } => spec_two_operands(
            if ftz {
                b"ex2.approx.ftz.f32"@
            } else {
                b"ex2.approx.f32"@
            },
            spec_f(dst_f),
            spec_f(src_f),
        ),
        KernelInst::RcpApproxFtzF32 { dst_f, src_f } => spec_two_operands(
            b"rcp.approx.ftz.f32"@,
            spec_f(dst_f),
            spec_f(src_f),
        ),
        KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f } => spec_three_operands(
            b"cvt.rn.bf16x2.f32"@,
            spec_r(dst_r),
            spec_f(hi_f),
            spec_f(lo_f),
        ),
        KernelInst::ShflSyncBflyF32 { dst_f, src_f, offset, clamp, membermask } => {
            spec_three_operands(
                b"shfl.sync.bfly.b32"@,
                spec_f(dst_f),
                spec_f(src_f),
                spec_encode_u32_dec(offset),
            ) + b", "@ + spec_encode_u32_dec(clamp) + b", "@ + b"0x"@ + spec_encode_hex8(membermask)
        },
        KernelInst::LdGlobalF32 { dst_f, addr_rd } => spec_two_operands(
            b"ld.global.f32"@,
            spec_f(dst_f),
            spec_pointer(addr_rd),
        ),
        KernelInst::StGlobalF32 { addr_rd, val_f } => spec_two_operands(
            b"st.global.f32"@,
            spec_pointer(addr_rd),
            spec_f(val_f),
        ),
        // Each of these two variants occupies one flat position but prints
        // two PTX rows. The internal separator belongs here so spec_encode_line
        // can terminate the second row exactly like any other instruction.
        KernelInst::LdGlobalBf16ToF32 { dst_f, tmp_h, addr_rd } => spec_two_operands(
            b"ld.global.b16"@,
            spec_h(tmp_h),
            spec_pointer(addr_rd),
        ) + spec_two_operands(b";\n    cvt.f32.bf16"@, spec_f(dst_f), spec_h(tmp_h)),
        KernelInst::StGlobalF32AsBf16 { addr_rd, tmp_h, val_f } => spec_two_operands(
            b"cvt.rn.bf16.f32"@,
            spec_h(tmp_h),
            spec_f(val_f),
        ) + spec_two_operands(b";\n    st.global.b16"@, spec_pointer(addr_rd), spec_h(tmp_h)),
        KernelInst::LdMatrixX4B16 { dst_r4, addr_r, trans } => spec_matrix(
            true,
            trans,
            dst_r4@,
            addr_r,
        ),
        KernelInst::StMatrixX4B16 { vals_r4, addr_r, trans } => spec_matrix(
            false,
            trans,
            vals_r4@,
            addr_r,
        ),
        // Rank in the mnemonic comes from the coordinate count. map_id is
        // not printed; the descriptor register and ordered coordinates are.
        // Check direction by the first operand: shared destination on load,
        // tensor destination on store.
        KernelInst::TmaLoadG2S { desc_rd, dst_smem, coords, mbar, .. } => b"cp.async.bulk.tensor."@
            + spec_encode_u64_dec(coords@.len() as u64) + spec_three_operands(
            b"d.shared::cta.global.tile.mbarrier::complete_tx::bytes"@,
            spec_shared(dst_smem),
            spec_tensor(desc_rd, coords@),
            spec_barrier(l, mbar),
        ),
        KernelInst::TmaStoreS2G { desc_rd, coords, src_smem, .. } => b"cp.async.bulk.tensor."@
            + spec_encode_u64_dec(coords@.len() as u64) + spec_two_operands(
            b"d.global.shared::cta.tile.bulk_group"@,
            spec_tensor(desc_rd, coords@),
            spec_shared(src_smem),
        ),
        KernelInst::BulkCommitGroup => b"cp.async.bulk.commit_group"@,
        KernelInst::BulkWaitGroup { max_pending, read_only } => {
            let op = b"cp.async.bulk.wait_group"@;
            let op = if read_only {
                op + b".read"@
            } else {
                op
            };
            op + b" "@ + spec_encode_u32_dec(max_pending)
        },
        KernelInst::FenceProxyAsyncSharedCta => b"fence.proxy.async.shared::cta"@,
        KernelInst::BarSync => b"bar.sync 0"@,
        KernelInst::MbarrierInit { target, expected_arrivals } => spec_two_operands(
            b"mbarrier.init.shared::cta.b64"@,
            spec_barrier(l, target),
            spec_encode_u32_dec(expected_arrivals),
        ),
        KernelInst::FenceMbarrierInitReleaseCluster => b"fence.mbarrier_init.release.cluster"@,
        KernelInst::MbarrierArriveExpectTx { target, tx_bytes } => spec_two_operands(
            b"mbarrier.arrive.expect_tx.shared::cta.b64 _,"@,
            spec_barrier(l, target),
            spec_encode_u32_dec(tx_bytes),
        ),
        KernelInst::MbarrierArrive { target } => b"mbarrier.arrive.shared::cta.b64 _, "@
            + spec_barrier(l, target),
        KernelInst::MbarrierWaitParity { target, parity, pred } => spec_three_operands(
            b"mbarrier.try_wait.parity.shared::cta.b64"@,
            spec_p(pred),
            spec_barrier(l, target),
            spec_parity(parity),
        ),
        KernelInst::SetMaxNReg { regs, is_inc } => (if is_inc {
            b"setmaxnreg.inc"@
        } else {
            b"setmaxnreg.dec"@
        }) + b".sync.aligned.u32 "@ + spec_encode_u32_dec(regs),
        KernelInst::MmaSyncBf16M16N8K16 { d_f4, a_r4, b_r2, c_f4 } => spec_three_operands(
            b"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"@,
            spec_floats(d_f4@),
            spec_words(a_r4@),
            spec_words(b_r2@),
        ) + b", "@ + spec_floats(c_f4@),
        KernelInst::WgmmaFence => b"wgmma.fence.sync.aligned"@,
        // SS names both inputs by descriptor. RS substitutes the A register
        // list and omits A's transpose flag. Both print fixed input scales
        // of 1 after scale_d; neither case checks the D list against n_dim.
        KernelInst::WgmmaMmaAsyncSsBf16 {
            d_regs,
            desc_a,
            desc_b,
            n_dim,
            scale_d,
            trans_a,
            trans_b,
        } => b"wgmma.mma_async.sync.aligned.m64n"@ + spec_encode_u32_dec(n_dim)
            + spec_three_operands(
            b"k16.f32.bf16.bf16"@,
            spec_floats(d_regs@),
            spec_rd(desc_a),
            spec_rd(desc_b),
        ) + b", "@ + spec_flag(scale_d) + b", 1, 1"@ + b", "@ + spec_flag(trans_a) + b", "@
            + spec_flag(trans_b),
        KernelInst::WgmmaMmaAsyncRsBf16 { d_regs, a_r4, desc_b, n_dim, scale_d, trans_b } => {
            b"wgmma.mma_async.sync.aligned.m64n"@ + spec_encode_u32_dec(n_dim)
                + spec_three_operands(
                b"k16.f32.bf16.bf16"@,
                spec_floats(d_regs@),
                spec_words(a_r4@),
                spec_rd(desc_b),
            ) + b", "@ + spec_flag(scale_d) + b", 1, 1"@ + b", "@ + spec_flag(trans_b)
        },
        KernelInst::WgmmaCommitGroup => b"wgmma.commit_group.sync.aligned"@,
        KernelInst::WgmmaWaitGroup { max_pending } => b"wgmma.wait_group.sync.aligned "@
            + spec_encode_u32_dec(max_pending),
    }
}

// A PC is a zero-based index into flat lines, not a text row or byte offset.
// Declarations add rows before PC 0, and even two single-row instructions can
// have different byte lengths (for example, register ids 9 and 10).
pub open spec fn spec_encode_line(l: CoreLaunch, line: FlatPtxLine) -> Seq<u8> {
    match line {
        FlatPtxLine::Label { id } => spec_label(id) + b":\n"@,
        FlatPtxLine::Inst { inst } => b"    "@ + spec_encode_inst(l, inst) + b";\n"@,
        FlatPtxLine::Branch { target_label } => b"    "@ + b"bra "@ + spec_label(target_label)
            + b";\n"@,
        FlatPtxLine::BranchIf { pred, negated, target_label } => b"    "@ + spec_branch_if(
            pred,
            negated,
            target_label,
        ) + b";\n"@,
        FlatPtxLine::Ret => b"    "@ + b"ret"@ + b";\n"@,
    }
}

pub open spec fn spec_encode_lines(l: CoreLaunch, lines: Seq<FlatPtxLine>) -> Seq<u8>
    decreases lines.len(),
{
    if lines.len() == 0 {
        Seq::empty()
    } else {
        spec_encode_lines(l, lines.drop_last()) + spec_encode_line(l, lines.last())
    }
}

pub open spec fn spec_close_bytes() -> Seq<u8> {
    b"}\n"@
}

/// Complete canonical PTX 8.7 byte sequence for `(launch, ast)`. Only the
/// lines supplied are printed: the implicit return of a structured program
/// must already be explicit in `ast.lines` before the closing bytes are added.
pub open spec fn spec_encode_ptx_module(l: CoreLaunch, ast: VerifiedPtxModule) -> Seq<u8> {
    spec_encode_decls(l, ast) + spec_encode_lines(l, ast.lines@) + spec_close_bytes()
}

} // verus!
