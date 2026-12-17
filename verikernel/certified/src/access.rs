//! Local affine F32 access search bound to complete canonical PTX. A match establishes
//! the instructions, not reachability, liveness, address safety or kernel correctness.
use crate::emit::*;
use verikernel_ptx_semantics::address::*;
use verikernel_ptx_semantics::encoding::*;
use verikernel_ptx_semantics::ir::*;
use verikernel_ptx_semantics::machine::*;
use verikernel_ptx_semantics::operational::*;
use verikernel_ptx_semantics::satisfaction::*;
use verikernel_ptx_semantics::theorems::*;
use verikernel_spec_model::CoreLaunch;
use vstd::prelude::*;

verus! {

/// Fixed by the consumer, independently of any proposed search order.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct AccessQuery {
    pub base: Reg64,
    pub index: Reg32,
    pub stride: u32,
    pub store: bool,
}

/// Zero-based flat line index and operands recovered from that occurrence.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct AccessSite {
    pub start: usize,
    pub tmp: Reg64,
    pub dst: Reg64,
    pub word: RegF32,
}

pub open spec fn access_at(p: &KernelProgram, q: AccessQuery, w: AccessSite) -> bool {
    let lines = kernel_lines(p);
    let k = w.start as int;
    &&& k + 2 < lines.len()
    &&& q.index.id < p.reg_r_count && w.word.id < p.reg_f_count
    &&& q.base.id < p.reg_rd_count && w.tmp.id < p.reg_rd_count && w.dst.id < p.reg_rd_count
    &&& q.base != w.tmp && q.base != w.dst && w.tmp != w.dst
    &&& lines[k] == (FlatPtxLine::Inst {
        inst: if q.stride == 1 {
            KernelInst::CvtU64U32 { dst_rd: w.tmp, src_r: q.index }
        } else {
            KernelInst::MulWideU32 {
                dst_rd: w.tmp,
                lhs_r: q.index,
                rhs_u32: U32Operand::Imm { val: q.stride },
            }
        },
    })
    &&& lines[k + 1] == (FlatPtxLine::Inst {
        inst: KernelInst::AddU64 { dst_rd: w.dst, lhs_rd: q.base, rhs_rd: w.tmp },
    })
    &&& lines[k + 2] == (FlatPtxLine::Inst {
        inst: if q.store {
            KernelInst::StGlobalF32 { addr_rd: w.dst, val_f: w.word }
        } else {
            KernelInst::LdGlobalF32 { dst_f: w.word, addr_rd: w.dst }
        },
    })
}

/// Conditional on reaching the site with the base and index initialized. The third
/// step can fault, even though the first two steps compute the address exactly modulo 2^64.
pub proof fn lemma_access_at_steps(
    p: &KernelProgram,
    q: AccessQuery,
    w: AccessSite,
    ctx: ThreadContext,
    s: ThreadState,
    n: nat,
    b: int,
    i: int,
)
    requires
        access_at(p, q, w),
        s.pc == w.start,
        spec_state_well_formed(s),
        spec_state_reg_counts_match(s, p),
        spec_current_rd(s, q.base) == Ok(b),
        spec_current_r(s, q.index) == Ok(i),
    ensures
        ({
            let lines = kernel_lines(p);
            let addr = spec_wrap64(b + i * q.stride);
            let t = spec_trace_state_after(lines, ctx, s, 1);
            let u = spec_trace_state_after(lines, ctx, s, 2);
            &&& spec_step(lines, ctx, s) == StepOutcome::Next(t)
            &&& t == spec_with_pc(spec_set_rd(s, w.tmp.id, i * q.stride), s.pc + 1)
            &&& spec_step_mem_event(lines, ctx, s, n) == None
            &&& spec_step(lines, ctx, t) == StepOutcome::Next(u)
            &&& u == spec_with_pc(spec_set_rd(t, w.dst.id, addr), s.pc + 2)
            &&& spec_step_mem_event(lines, ctx, t, n + 1) == None
            &&& spec_current_rd(u, w.dst) == Ok(addr)
            &&& f32_access_effects(
                u,
                addr,
                w.word,
                q.store,
                n + 2,
                spec_step(lines, ctx, u),
                spec_step_mem_event(lines, ctx, u, n + 2),
            )
        }),
{
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(f32_access_effects);
    lemma_indexed_f32_access(
        kernel_lines(p),
        ctx,
        s,
        n,
        q.base,
        q.index,
        w.tmp,
        w.dst,
        q.stride,
        w.word,
        q.store,
        b,
        i,
    );
}

// The projection only normalizes instructions containing vectors. Each of the
// scalar instructions in access_at is its own unique preimage.
fn recognize(p: &KernelProgram, lines: &[FlatPtxLine], q: AccessQuery, k: usize) -> (res: Option<
    AccessSite,
>)
    requires
        spec_line_values(lines@) == spec_line_values(kernel_lines(p)),
    ensures
        res.is_some() ==> res->Some_0.start == k && access_at(p, q, res->Some_0),
        forall|w: AccessSite| #[trigger] access_at(p, q, w) && w.start == k ==> res == Some(w),
{
    assert(spec_line_values(lines@).len() == lines@.len());
    assert(spec_line_values(kernel_lines(p)).len() == kernel_lines(p).len());
    if k >= lines.len() || lines.len() - k < 3 {
        return None;
    }
    proof {
        let original = kernel_lines(p);
        assert(spec_line_values(lines@)[k as int] == spec_line_values(original)[k as int]);
        assert(spec_line_values(lines@)[k + 1] == spec_line_values(original)[k + 1]);
        assert(spec_line_values(lines@)[k + 2] == spec_line_values(original)[k + 2]);
    }
    let tmp = match &lines[k] {
        FlatPtxLine::Inst { inst: KernelInst::CvtU64U32 { dst_rd, src_r } } if q.stride == 1
            && src_r.id == q.index.id => *dst_rd,
        FlatPtxLine::Inst {
            inst: KernelInst::MulWideU32 { dst_rd, lhs_r, rhs_u32: U32Operand::Imm { val } },
        } if q.stride != 1 && *val == q.stride && lhs_r.id == q.index.id => *dst_rd,
        _ => return None,
    };
    let dst = match &lines[k + 1] {
        FlatPtxLine::Inst { inst: KernelInst::AddU64 { dst_rd, lhs_rd, rhs_rd } } if lhs_rd.id
            == q.base.id && rhs_rd.id == tmp.id => *dst_rd,
        _ => return None,
    };
    let word = match &lines[k + 2] {
        FlatPtxLine::Inst { inst: KernelInst::LdGlobalF32 { dst_f, addr_rd } } if !q.store
            && addr_rd.id == dst.id => *dst_f,
        FlatPtxLine::Inst { inst: KernelInst::StGlobalF32 { addr_rd, val_f } } if q.store
            && addr_rd.id == dst.id => *val_f,
        _ => return None,
    };
    if q.index.id >= p.reg_r_count || word.id >= p.reg_f_count || q.base.id >= p.reg_rd_count
        || tmp.id >= p.reg_rd_count || dst.id >= p.reg_rd_count || tmp.id == q.base.id || dst.id
        == q.base.id || dst.id == tmp.id {
        return None;
    }
    Some(AccessSite { start: k, tmp, dst, word })
}

const MAX_HINTS: usize = 64;

fn search(p: &KernelProgram, lines: &[FlatPtxLine], q: AccessQuery, hints: &[[u32; 6]]) -> (res:
    Option<AccessSite>)
    requires
        spec_line_values(lines@) == spec_line_values(kernel_lines(p)),
    ensures
        res.is_some() == (exists|w: AccessSite| access_at(p, q, w)),
        res.is_some() ==> access_at(p, q, res->Some_0),
{
    if hints.len() <= MAX_HINTS {
        let mut i = 0;
        while i < hints.len()
            invariant
                i <= hints.len() <= MAX_HINTS,
                spec_line_values(lines@) == spec_line_values(kernel_lines(p)),
            decreases hints.len() - i,
        {
            let h = hints[i];
            if h[1] == q.base.id && h[2] == q.index.id && h[3] == q.stride {
                if let Some(w) = recognize(p, lines, q, h[0] as usize) {
                    if h[4] == w.tmp.id && h[5] == w.dst.id {
                        return Some(w);
                    }
                }
            }
            i += 1;
        }
    }
    let mut k = 0;
    while k < lines.len()
        invariant
            k <= lines.len(),
            spec_line_values(lines@) == spec_line_values(kernel_lines(p)),
            forall|w: AccessSite| w.start < k ==> !(#[trigger] access_at(p, q, w)),
        decreases lines.len() - k,
    {
        if let Some(w) = recognize(p, lines, q, k) {
            return Some(w);
        }
        k += 1;
    }
    assert(spec_line_values(lines@).len() == lines@.len());
    assert(spec_line_values(kernel_lines(p)).len() == kernel_lines(p).len());
    None
}

fn same_bytes(a: &[u8], b: &[u8]) -> (equal: bool)
    ensures
        equal == (a@ == b@),
{
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len()
        invariant
            i <= a.len() == b.len(),
            forall|j: int| 0 <= j < i ==> a@[j] == b@[j],
        decreases a.len() - i,
    {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    assert(a@ =~= b@);
    true
}

/// Only `Absent` and `Found` concern the supplied PTX. None is a kernel verdict.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum AccessMatch {
    PtxMismatch,
    Absent,
    Found(AccessSite),
}

/// Compare all supplied bytes with the canonical encoding before searching its lowering.
/// Each optional candidate is `[start, base_rd, index_r, stride, tmp_rd, addr_rd]`.
/// Skip batches exceeding 64 entries. Only a validated hit can bypass the complete scan.
pub fn find_access(
    l: &CoreLaunch,
    p: &KernelProgram,
    ptx: &[u8],
    q: AccessQuery,
    hints: &[[u32; 6]],
) -> (res: Result<AccessMatch, EmitError>)
    ensures
        res.is_ok() == spec_program_emittable(*l, *p),
        res.is_ok() ==> ({
            let outcome = res->Ok_0;
            let bound = spec_ptx_refines_program(*l, *p, ptx@);
            let occurs = exists|w: AccessSite| access_at(p, q, w);
            &&& (outcome != AccessMatch::PtxMismatch) == bound
            &&& forall|ast: VerifiedPtxModule|
                spec_ast_refines_program(*l, *p, ast) ==> bound == (ptx@
                    == #[trigger] spec_encode_ptx_module(*l, ast))
            &&& (outcome is Found) == (bound && occurs)
            &&& (outcome is Found) ==> access_at(p, q, outcome->Found_0)
        }),
{
    let (module, canonical) = lower_and_encode_ptx(l, p)?;
    proof {
        assert forall|ast: VerifiedPtxModule|
            spec_ast_refines_program(*l, *p, ast) implies canonical@
            == #[trigger] spec_encode_ptx_module(*l, ast) by {
            lemma_same_encoding(*l, *p, module, ast);
        }
    }
    if !same_bytes(ptx, &canonical) {
        return Ok(AccessMatch::PtxMismatch);
    }
    match search(p, &module.lines, q, hints) {
        Some(w) => Ok(AccessMatch::Found(w)),
        None => Ok(AccessMatch::Absent),
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use verikernel_spec_model::{CoreParamDecl, CoreParamKind, DimExpr, TargetArch};
    use AccessMatch::*;
    use KernelInst::*;

    const LOAD: AccessQuery = AccessQuery {
        base: Reg64 { id: 0 },
        index: Reg32 { id: 0 },
        stride: 4,
        store: false,
    };
    const FIRST: AccessSite = AccessSite {
        start: 3,
        tmp: Reg64 { id: 2 },
        dst: Reg64 { id: 3 },
        word: RegF32 { id: 0 },
    };
    const HINT: [u32; 6] = [3, 0, 0, 4, 2, 3];

    fn rd(id: u32) -> Reg64 {
        Reg64 { id }
    }

    fn inst(inst: KernelInst) -> KernelStmt {
        KernelStmt::Inst {
            site_id: u32::MAX,
            inst,
        }
    }

    fn launch() -> CoreLaunch {
        CoreLaunch {
            entry_name: b"indexed_copy".to_vec(),
            target_arch: TargetArch::Sm120a,
            block: [1; 3],
            grid: [DimExpr::Const { val: 1 }; 3],
            static_smem_bytes: 0,
            dynamic_smem_bytes: 0,
            max_smem_limit: 0,
            maxnreg: None,
            params: vec![
                CoreParamDecl {
                    param_id: 0,
                    name: b"src".to_vec(),
                    kind: CoreParamKind::Ptr { buf_id: 0 },
                },
                CoreParamDecl {
                    param_id: 1,
                    name: b"dst".to_vec(),
                    kind: CoreParamKind::Ptr { buf_id: 1 },
                },
            ],
            tensor_maps: vec![],
            shared_regions: vec![],
        }
    }

    fn mul(tmp: u32, rhs_u32: U32Operand) -> KernelStmt {
        inst(MulWideU32 {
            dst_rd: rd(tmp),
            lhs_r: LOAD.index,
            rhs_u32,
        })
    }

    fn add(dst: u32, base: u32, tmp: u32) -> KernelStmt {
        inst(AddU64 {
            dst_rd: rd(dst),
            lhs_rd: rd(base),
            rhs_rd: rd(tmp),
        })
    }

    fn load(tmp: u32, dst: u32, word: u32) -> [KernelStmt; 3] {
        [
            mul(tmp, U32Operand::Imm { val: 4 }),
            add(dst, 0, tmp),
            inst(LdGlobalF32 {
                dst_f: RegF32 { id: word },
                addr_rd: rd(dst),
            }),
        ]
    }

    fn indexed_copy() -> KernelProgram {
        let mut body = vec![
            inst(LoadParamU64 {
                dst_rd: rd(0),
                param_id: 0,
            }),
            inst(LoadParamU64 {
                dst_rd: rd(1),
                param_id: 1,
            }),
            inst(MovU32 {
                dst_r: LOAD.index,
                src_u32: U32Operand::Imm { val: 0 },
            }),
        ];
        body.extend(load(2, 3, 0));
        body.extend([
            mul(4, U32Operand::Imm { val: 4 }),
            add(5, 1, 4),
            inst(StGlobalF32 {
                addr_rd: rd(5),
                val_f: FIRST.word,
            }),
        ]);
        KernelProgram {
            reg_p_count: 0,
            reg_h_count: 0,
            reg_r_count: 1,
            reg_rd_count: 6,
            reg_f_count: 1,
            body,
        }
    }

    fn on_canonical_ptx(
        l: &CoreLaunch,
        p: &KernelProgram,
        q: AccessQuery,
        hints: &[[u32; 6]],
    ) -> AccessMatch {
        let ptx = encode_ptx(l, p).unwrap();
        find_access(l, p, &ptx, q, hints).unwrap()
    }

    #[test]
    fn indexed_copy_load_and_store() {
        let l = launch();
        let p = indexed_copy();
        let store = AccessQuery {
            base: rd(1),
            store: true,
            ..LOAD
        };
        let second = AccessSite {
            start: 6,
            tmp: rd(4),
            dst: rd(5),
            ..FIRST
        };
        let hints = [HINT, [6, 1, 0, 4, 4, 5]];
        for h in [&[][..], &hints, &hints[..1]] {
            assert_eq!(on_canonical_ptx(&l, &p, LOAD, h), Found(FIRST));
            assert_eq!(on_canonical_ptx(&l, &p, store, h), Found(second));
        }
        for q in [
            AccessQuery {
                store: true,
                ..LOAD
            },
            AccessQuery {
                base: rd(1),
                ..LOAD
            },
            AccessQuery {
                index: Reg32 { id: 1 },
                ..LOAD
            },
            AccessQuery { stride: 8, ..LOAD },
        ] {
            assert_eq!(on_canonical_ptx(&l, &p, q, &hints), Absent);
        }
    }

    #[test]
    fn only_a_complete_candidate_prioritizes_a_later_occurrence() {
        let l = launch();
        let mut p = indexed_copy();
        let later = [9, 0, 0, 4, 4, 5];
        let site = AccessSite {
            start: 9,
            tmp: rd(4),
            dst: rd(5),
            word: RegF32 { id: 1 },
        };
        p.reg_f_count = 2;
        p.body.extend(load(4, 5, 1));
        assert_eq!(on_canonical_ptx(&l, &p, LOAD, &[]), Found(FIRST));
        assert_eq!(on_canonical_ptx(&l, &p, LOAD, &[HINT, later]), Found(FIRST));
        assert_eq!(on_canonical_ptx(&l, &p, LOAD, &[later, HINT]), Found(site));
        let huge = [u32::MAX, 0, 0, 4, 4, 5];
        assert_eq!(on_canonical_ptx(&l, &p, LOAD, &[huge, later]), Found(site));
        for i in 0..6 {
            let mut stale = later;
            stale[i] = u32::MAX;
            assert_eq!(on_canonical_ptx(&l, &p, LOAD, &[stale]), Found(FIRST));
        }
        assert_eq!(
            on_canonical_ptx(&l, &p, LOAD, &[later; MAX_HINTS]),
            Found(site)
        );
        assert_eq!(
            on_canonical_ptx(&l, &p, LOAD, &[later; MAX_HINTS + 1]),
            Found(FIRST)
        );
        p.body[3] = mul(2, U32Operand::Imm { val: 8 });
        assert_eq!(on_canonical_ptx(&l, &p, LOAD, &[HINT, huge]), Found(site));
        assert_eq!(on_canonical_ptx(&l, &p, LOAD, &[]), Found(site));
        assert_eq!(
            on_canonical_ptx(&l, &indexed_copy(), LOAD, &[later]),
            Found(FIRST)
        );
    }

    #[test]
    fn unit_stride_requires_conversion_and_other_strides_require_immediates() {
        let l = launch();
        let mut p = indexed_copy();
        let unit = AccessQuery { stride: 1, ..LOAD };
        p.body[3] = mul(2, U32Operand::Imm { val: 1 });
        assert_eq!(on_canonical_ptx(&l, &p, unit, &[]), Absent);
        p.body[3] = inst(CvtU64U32 {
            dst_rd: rd(2),
            src_r: LOAD.index,
        });
        assert_eq!(on_canonical_ptx(&l, &p, unit, &[HINT]), Found(FIRST));
        assert_eq!(on_canonical_ptx(&l, &p, LOAD, &[HINT]), Absent);
        p.body[3] = mul(2, U32Operand::Reg { reg: LOAD.index });
        assert_eq!(on_canonical_ptx(&l, &p, LOAD, &[HINT]), Absent);
    }

    #[test]
    fn reject_aliases_undeclared_registers_and_broken_chains() {
        let l = launch();
        for (tmp, dst, word) in [
            (0, 3, 0),
            (2, 0, 0),
            (2, 2, 0),
            (6, 3, 0),
            (2, 6, 0),
            (2, 3, 1),
        ] {
            let mut p = indexed_copy();
            p.body.splice(3..6, load(tmp, dst, word));
            assert_eq!(on_canonical_ptx(&l, &p, LOAD, &[HINT]), Absent);
        }
        for broken in [add(3, 0, 4), add(3, 1, 2), add(4, 0, 2)] {
            let mut p = indexed_copy();
            p.body[4] = broken;
            assert_eq!(on_canonical_ptx(&l, &p, LOAD, &[HINT]), Absent);
        }
        let mut p = indexed_copy();
        p.reg_r_count = 0;
        assert_eq!(on_canonical_ptx(&l, &p, LOAD, &[HINT]), Absent);
        let mut p = indexed_copy();
        p.body[4] = add(3, 6, 2);
        let undeclared = AccessQuery {
            base: rd(6),
            ..LOAD
        };
        assert_eq!(on_canonical_ptx(&l, &p, undeclared, &[]), Absent);
    }

    #[test]
    fn require_adjacent_flat_instructions() {
        let l = launch();
        let mut p = indexed_copy();
        p.body.insert(5, add(3, 1, 4));
        assert_eq!(on_canonical_ptx(&l, &p, LOAD, &[HINT]), Absent);
        for end in 0..6 {
            let mut p = indexed_copy();
            p.body.truncate(end);
            assert_eq!(on_canonical_ptx(&l, &p, LOAD, &[HINT]), Absent);
        }
        for range in [3..5, 4..6, 3..6] {
            let mut p = indexed_copy();
            p.reg_p_count = 1;
            let start = range.start;
            let complete = range.len() == 3;
            let then_body = p.body.drain(range).collect();
            p.body.insert(
                start,
                KernelStmt::If {
                    site_id: 3,
                    cond: Pred { id: 0 },
                    then_body,
                    else_body: vec![],
                },
            );
            let expected = if complete {
                Found(AccessSite { start: 4, ..FIRST })
            } else {
                Absent
            };
            assert_eq!(on_canonical_ptx(&l, &p, LOAD, &[HINT]), expected);
        }
    }

    #[test]
    fn complete_ptx_must_match_before_any_search() {
        let l = launch();
        let p = indexed_copy();
        let mut ptx = encode_ptx(&l, &p).unwrap();
        for h in [&[][..], &[HINT][..], &[HINT; MAX_HINTS + 1][..]] {
            let check = |bytes: &[u8]| find_access(&l, &p, bytes, LOAD, h).unwrap();
            assert_eq!(check(&ptx), Found(FIRST));
            // Includes all declarations, the unrelated store, ret and final newline.
            for i in 0..ptx.len() {
                ptx[i] ^= 1;
                assert_eq!(check(&ptx), PtxMismatch, "mutation at byte {i}");
                ptx[i] ^= 1;
            }
            assert_eq!(check(&ptx[..ptx.len() - 1]), PtxMismatch);
            ptx.push(b'\n');
            assert_eq!(check(&ptx), PtxMismatch);
            ptx.pop();
        }
    }

    #[test]
    fn stale_candidates_cannot_bind_another_program_or_invent_an_occurrence() {
        let l = launch();
        let mut p = indexed_copy();
        let old = encode_ptx(&l, &p).unwrap();
        p.body[3] = mul(2, U32Operand::Imm { val: 8 });
        let new = encode_ptx(&l, &p).unwrap();
        let forged = [6, 0, 0, 4, 4, 5];
        for h in [
            &[][..],
            &[HINT, forged],
            &[forged, HINT],
            &[HINT; MAX_HINTS + 1],
        ] {
            assert_eq!(find_access(&l, &p, &old, LOAD, h), Ok(PtxMismatch));
            assert_eq!(find_access(&l, &p, &new, LOAD, h), Ok(Absent));
            let updated = AccessQuery { stride: 8, ..LOAD };
            assert_eq!(find_access(&l, &p, &new, updated, h), Ok(Found(FIRST)));
        }
    }

    #[test]
    fn structural_error_precedes_candidate_search() {
        let mut p = indexed_copy();
        p.body.push(inst(LoadParamU64 {
            dst_rd: rd(0),
            param_id: 2,
        }));
        for h in [&[][..], &[HINT][..], &[HINT; MAX_HINTS + 1][..]] {
            assert_eq!(
                find_access(&launch(), &p, b"", LOAD, h),
                Err(EmitError::UnknownParamId)
            );
        }
    }
}
