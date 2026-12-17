//! Local affine F32 access search in lowered PTX. A match establishes the three
//! instructions, not reachability, liveness, address safety or kernel correctness.
use crate::emit::*;
use verikernel_ptx_semantics::ir::*;
use verikernel_ptx_semantics::machine::*;
use verikernel_ptx_semantics::satisfaction::*;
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

/// Each optional candidate is `[start, base_rd, index_r, stride, tmp_rd, addr_rd]`.
/// Skip batches exceeding 64 entries. Only a validated hit can bypass the complete scan.
/// `Ok(None)` means no occurrence, not a verdict on the program.
pub fn find_access(l: &CoreLaunch, p: &KernelProgram, q: AccessQuery, hints: &[[u32; 6]]) -> (res:
    Result<Option<AccessSite>, EmitError>)
    ensures
        res.is_ok() == spec_program_emittable(*l, *p),
        res.is_ok() ==> res->Ok_0.is_some() == (exists|w: AccessSite| access_at(p, q, w)),
        res.is_ok() && res->Ok_0.is_some() ==> access_at(p, q, res->Ok_0->Some_0),
{
    let module = lower_ptx(l, p)?;
    let lines = module.lines.as_slice();
    if hints.len() <= MAX_HINTS {
        let mut i = 0;
        while i < hints.len()
            invariant
                i <= hints.len() <= MAX_HINTS,
                spec_program_emittable(*l, *p),
                spec_line_values(lines@) == spec_line_values(kernel_lines(p)),
            decreases hints.len() - i,
        {
            let h = hints[i];
            if h[1] == q.base.id && h[2] == q.index.id && h[3] == q.stride {
                if let Some(w) = recognize(p, lines, q, h[0] as usize) {
                    if h[4] == w.tmp.id && h[5] == w.dst.id {
                        return Ok(Some(w));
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
            spec_program_emittable(*l, *p),
            spec_line_values(lines@) == spec_line_values(kernel_lines(p)),
            forall|w: AccessSite| w.start < k ==> !(#[trigger] access_at(p, q, w)),
        decreases lines.len() - k,
    {
        if let Some(w) = recognize(p, lines, q, k) {
            return Ok(Some(w));
        }
        k += 1;
    }
    Ok(None)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use verikernel_spec_model::{CoreParamDecl, CoreParamKind, DimExpr, TargetArch};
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
            assert_eq!(find_access(&l, &p, LOAD, h), Ok(Some(FIRST)));
            assert_eq!(find_access(&l, &p, store, h), Ok(Some(second)));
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
            assert_eq!(find_access(&l, &p, q, &hints), Ok(None));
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
        assert_eq!(find_access(&l, &p, LOAD, &[]), Ok(Some(FIRST)));
        let huge = [u32::MAX, 0, 0, 4, 4, 5];
        assert_eq!(find_access(&l, &p, LOAD, &[huge, later]), Ok(Some(site)));
        for i in 0..6 {
            let mut stale = later;
            stale[i] = u32::MAX;
            assert_eq!(find_access(&l, &p, LOAD, &[stale]), Ok(Some(FIRST)));
        }
        assert_eq!(
            find_access(&l, &p, LOAD, &[later; MAX_HINTS]),
            Ok(Some(site))
        );
        assert_eq!(
            find_access(&l, &p, LOAD, &[later; MAX_HINTS + 1]),
            Ok(Some(FIRST))
        );
        p.body[3] = mul(2, U32Operand::Imm { val: 8 });
        assert_eq!(find_access(&l, &p, LOAD, &[HINT, huge]), Ok(Some(site)));
        assert_eq!(find_access(&l, &p, LOAD, &[]), Ok(Some(site)));
        assert_eq!(
            find_access(&l, &indexed_copy(), LOAD, &[later]),
            Ok(Some(FIRST))
        );
    }

    #[test]
    fn unit_stride_requires_conversion_and_other_strides_require_immediates() {
        let l = launch();
        let mut p = indexed_copy();
        let unit = AccessQuery { stride: 1, ..LOAD };
        p.body[3] = mul(2, U32Operand::Imm { val: 1 });
        assert_eq!(find_access(&l, &p, unit, &[]), Ok(None));
        p.body[3] = inst(CvtU64U32 {
            dst_rd: rd(2),
            src_r: LOAD.index,
        });
        assert_eq!(find_access(&l, &p, unit, &[HINT]), Ok(Some(FIRST)));
        assert_eq!(find_access(&l, &p, LOAD, &[HINT]), Ok(None));
        p.body[3] = mul(2, U32Operand::Reg { reg: LOAD.index });
        assert_eq!(find_access(&l, &p, LOAD, &[HINT]), Ok(None));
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
            assert_eq!(find_access(&l, &p, LOAD, &[HINT]), Ok(None));
        }
        for broken in [add(3, 0, 4), add(3, 1, 2), add(4, 0, 2)] {
            let mut p = indexed_copy();
            p.body[4] = broken;
            assert_eq!(find_access(&l, &p, LOAD, &[HINT]), Ok(None));
        }
        let mut p = indexed_copy();
        p.reg_r_count = 0;
        assert_eq!(find_access(&l, &p, LOAD, &[HINT]), Ok(None));
        let mut p = indexed_copy();
        p.body[4] = add(3, 6, 2);
        let undeclared = AccessQuery {
            base: rd(6),
            ..LOAD
        };
        assert_eq!(find_access(&l, &p, undeclared, &[]), Ok(None));
    }

    #[test]
    fn require_adjacent_flat_instructions() {
        let l = launch();
        let mut p = indexed_copy();
        p.body.insert(5, add(3, 1, 4));
        assert_eq!(find_access(&l, &p, LOAD, &[HINT]), Ok(None));
        for end in 0..6 {
            let mut p = indexed_copy();
            p.body.truncate(end);
            assert_eq!(find_access(&l, &p, LOAD, &[HINT]), Ok(None));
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
            let expected = complete.then_some(AccessSite { start: 4, ..FIRST });
            assert_eq!(find_access(&l, &p, LOAD, &[HINT]), Ok(expected));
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
                find_access(&launch(), &p, LOAD, h),
                Err(EmitError::UnknownParamId)
            );
        }
    }
}
