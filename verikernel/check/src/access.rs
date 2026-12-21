//! Local affine F32 access search bound to complete canonical PTX. A match establishes
//! the instructions, not reachability, liveness, address safety or kernel correctness.
use crate::model_proofs::address::*;
use verikernel_format::emit::*;
use verikernel_format::encoding_lemmas::*;
use verikernel_model::address::*;
use verikernel_model::encoding::*;
use verikernel_model::ir::*;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::*;
use verikernel_model::theorems::*;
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
fn recognize(m: &VerifiedPtxModule, q: AccessQuery, k: usize) -> (res: Option<AccessSite>)
    ensures
        forall|l: CoreLaunch, p: KernelProgram| #[trigger]
            spec_ast_refines_program(l, p, *m) ==> {
                &&& res.is_some() ==> res->Some_0.start == k && access_at(&p, q, res->Some_0)
                &&& forall|w: AccessSite| #[trigger]
                    access_at(&p, q, w) && w.start == k ==> res == Some(w)
            },
{
    let lines = &m.lines;
    proof {
        assert forall|l: CoreLaunch, p: KernelProgram| #[trigger]
            spec_ast_refines_program(l, p, *m) implies {
            let original = kernel_lines(&p);
            &&& lines@.len() == original.len()
            &&& k + 2 < lines@.len() ==> {
                &&& spec_line_value(lines@[k as int]) == spec_line_value(original[k as int])
                &&& spec_line_value(lines@[k + 1]) == spec_line_value(original[k + 1])
                &&& spec_line_value(lines@[k + 2]) == spec_line_value(original[k + 2])
            }
        } by {
            let original = kernel_lines(&p);
            assert(spec_line_values(lines@).len() == lines@.len());
            assert(spec_line_values(original).len() == original.len());
            if k + 2 < lines@.len() {
                assert(spec_line_values(lines@)[k as int] == spec_line_values(original)[k as int]);
                assert(spec_line_values(lines@)[k + 1] == spec_line_values(original)[k + 1]);
                assert(spec_line_values(lines@)[k + 2] == spec_line_values(original)[k + 2]);
            }
        }
    }
    if k >= lines.len() || lines.len() - k < 3 {
        return None;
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
    if q.index.id >= m.reg_r || word.id >= m.reg_f || q.base.id >= m.reg_rd || tmp.id >= m.reg_rd
        || dst.id >= m.reg_rd || tmp.id == q.base.id || dst.id == q.base.id || dst.id == tmp.id {
        return None;
    }
    Some(AccessSite { start: k, tmp, dst, word })
}

const MAX_HINTS: usize = 64;

fn search(m: &VerifiedPtxModule, q: AccessQuery, hints: &[[u32; 6]]) -> (res: Option<AccessSite>)
    ensures
        forall|l: CoreLaunch, p: KernelProgram| #[trigger]
            spec_ast_refines_program(l, p, *m) ==> {
                &&& res.is_some() == (exists|w: AccessSite| access_at(&p, q, w))
                &&& res.is_some() ==> access_at(&p, q, res->Some_0)
            },
{
    if hints.len() <= MAX_HINTS {
        let mut i = 0;
        while i < hints.len()
            invariant
                i <= hints.len() <= MAX_HINTS,
            decreases hints.len() - i,
        {
            let h = hints[i];
            if h[1] == q.base.id && h[2] == q.index.id && h[3] == q.stride {
                if let Some(w) = recognize(m, q, h[0] as usize) {
                    if h[4] == w.tmp.id && h[5] == w.dst.id {
                        return Some(w);
                    }
                }
            }
            i += 1;
        }
    }
    let mut k = 0;
    while k < m.lines.len()
        invariant
            k <= m.lines.len(),
            forall|l: CoreLaunch, p: KernelProgram, w: AccessSite| #[trigger]
                spec_ast_refines_program(l, p, *m) && w.start < k ==> !(#[trigger] access_at(
                    &p,
                    q,
                    w,
                )),
        decreases m.lines.len() - k,
    {
        if let Some(w) = recognize(m, q, k) {
            return Some(w);
        }
        k += 1;
    }
    assert forall|l: CoreLaunch, p: KernelProgram| #[trigger]
        spec_ast_refines_program(l, p, *m) implies kernel_lines(&p).len() == k by {
        assert(spec_line_values(m.lines@).len() == m.lines@.len());
        assert(spec_line_values(kernel_lines(&p)).len() == kernel_lines(&p).len());
    }
    None
}

pub(crate) fn same_bytes(a: &[u8], b: &[u8]) -> (equal: bool)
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

/// The owned lowering used to encode the matched PTX, not a kernel verdict.
pub struct BoundPtx {
    module: VerifiedPtxModule,
}

impl BoundPtx {
    /// Relate the same module to both the structured program and the complete bytes.
    /// Different programs can share a lowering, for example after changing site IDs.
    pub closed spec fn rep(&self, l: &CoreLaunch, p: &KernelProgram, ptx: Seq<u8>) -> bool {
        &&& spec_ast_refines_program(*l, *p, self.module)
        &&& ptx == spec_encode_ptx_module(*l, self.module)
        &&& spec_labels_unique(kernel_lines(p))
    }

    /// Each optional candidate is `[start, base_rd, index_r, stride, tmp_rd, addr_rd]`.
    /// Skip batches exceeding 64 entries. Only a validated hit can bypass the complete scan.
    pub fn find_access(&self, q: AccessQuery, hints: &[[u32; 6]]) -> (res: Option<AccessSite>)
        ensures
            forall|l: &CoreLaunch, p: &KernelProgram, ptx: Seq<u8>| #[trigger]
                self.rep(l, p, ptx) ==> {
                    &&& res.is_some() == (exists|w: AccessSite| access_at(p, q, w))
                    &&& res.is_some() ==> access_at(p, q, res->Some_0)
                },
    {
        search(&self.module, q, hints)
    }
}

/// Reject structural errors before comparing bytes. Only an exact match retains the lowering.
pub fn bind_ptx(l: &CoreLaunch, p: &KernelProgram, ptx: &[u8]) -> (res: Result<
    Option<BoundPtx>,
    EmitError,
>)
    ensures
        res.is_ok() == spec_program_emittable(*l, *p),
        res.is_ok() ==> ({
            let outcome = res->Ok_0;
            let bound = spec_ptx_refines_program(*l, *p, ptx@);
            &&& outcome.is_some() == bound
            &&& forall|ast: VerifiedPtxModule|
                spec_ast_refines_program(*l, *p, ast) ==> bound == (ptx@
                    == #[trigger] spec_encode_ptx_module(*l, ast))
            &&& outcome.is_some() ==> outcome->Some_0.rep(l, p, ptx@)
            &&& outcome.is_some() ==> spec_labels_unique(kernel_lines(p))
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
        return Ok(None);
    }
    proof {
        // The implicit return adds no label to the structured lowering.
        lemma_lower_body_labels_unique_and_scoped(p.body@, 1);
        let body = spec_lower_body(p.body@, 1);
        let lines = kernel_lines(p);
        assert forall|i: int, j: int| 0 <= i < j < lines.len() implies match (#[trigger]
            lines[i],
            #[trigger] lines[j],
        ) {
            (FlatPtxLine::Label { id: a }, FlatPtxLine::Label { id: b }) => a != b,
            _ => true,
        } by {
            if j < body.len() {
                assert(lines[i] == body[i] && lines[j] == body[j]);
            }
        }
    }
    Ok(Some(BoundPtx { module }))
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use verikernel_model::launch::{CoreParamDecl, CoreParamKind, DimExpr, TargetArch};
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

    fn bind_canonical(l: &CoreLaunch, p: &KernelProgram) -> BoundPtx {
        let ptx = encode_ptx(l, p).unwrap();
        bind_ptx(l, p, &ptx).unwrap().unwrap()
    }

    #[test]
    fn indexed_copy_load_and_store() {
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
        for target_arch in [TargetArch::Sm90a, TargetArch::Sm120a] {
            let l = CoreLaunch {
                target_arch,
                ..launch()
            };
            let mut p = indexed_copy();
            let bytes = encode_ptx(&l, &p).unwrap();
            let bound = bind_ptx(&l, &p, &bytes).unwrap().unwrap();
            // The out-of-bounds control has the same triples but needs its own binding.
            p.body[2] = inst(MovU32 {
                dst_r: LOAD.index,
                src_u32: U32Operand::Imm { val: 1 },
            });
            assert!(bind_ptx(&l, &p, &bytes).unwrap().is_none());
            let control = bind_canonical(&l, &p);
            for module in [&bound, &control] {
                for h in [&[][..], &hints, &hints[..1]] {
                    assert_eq!(module.find_access(LOAD, h), Some(FIRST));
                    assert_eq!(module.find_access(store, h), Some(second));
                }
            }
        }
    }

    #[test]
    fn candidates_cannot_override_the_access_query() {
        let bound = bind_canonical(&launch(), &indexed_copy());
        let hints = [HINT, [6, 1, 0, 4, 4, 5]];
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
            assert_eq!(bound.find_access(q, &hints), None);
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
        let bound = bind_canonical(&l, &p);
        assert_eq!(bound.find_access(LOAD, &[]), Some(FIRST));
        assert_eq!(bound.find_access(LOAD, &[HINT, later]), Some(FIRST));
        assert_eq!(bound.find_access(LOAD, &[later, HINT]), Some(site));
        let huge = [u32::MAX, 0, 0, 4, 4, 5];
        assert_eq!(bound.find_access(LOAD, &[huge, later]), Some(site));
        for i in 0..6 {
            let mut stale = later;
            stale[i] = u32::MAX;
            assert_eq!(bound.find_access(LOAD, &[stale]), Some(FIRST));
        }
        assert_eq!(bound.find_access(LOAD, &[later; MAX_HINTS]), Some(site));
        assert_eq!(
            bound.find_access(LOAD, &[later; MAX_HINTS + 1]),
            Some(FIRST)
        );
        p.body[3] = mul(2, U32Operand::Imm { val: 8 });
        let bound = bind_canonical(&l, &p);
        assert_eq!(bound.find_access(LOAD, &[HINT, huge]), Some(site));
        assert_eq!(bound.find_access(LOAD, &[]), Some(site));
        assert_eq!(
            bind_canonical(&l, &indexed_copy()).find_access(LOAD, &[later]),
            Some(FIRST)
        );
    }

    #[test]
    fn unit_stride_requires_conversion_and_other_strides_require_immediates() {
        let l = launch();
        let mut p = indexed_copy();
        let unit = AccessQuery { stride: 1, ..LOAD };
        p.body[3] = mul(2, U32Operand::Imm { val: 1 });
        assert_eq!(bind_canonical(&l, &p).find_access(unit, &[]), None);
        p.body[3] = inst(CvtU64U32 {
            dst_rd: rd(2),
            src_r: LOAD.index,
        });
        let bound = bind_canonical(&l, &p);
        assert_eq!(bound.find_access(unit, &[HINT]), Some(FIRST));
        assert_eq!(bound.find_access(LOAD, &[HINT]), None);
        p.body[3] = mul(2, U32Operand::Reg { reg: LOAD.index });
        assert_eq!(bind_canonical(&l, &p).find_access(LOAD, &[HINT]), None);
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
            assert_eq!(bind_canonical(&l, &p).find_access(LOAD, &[HINT]), None);
        }
        for broken in [add(3, 0, 4), add(3, 1, 2), add(4, 0, 2)] {
            let mut p = indexed_copy();
            p.body[4] = broken;
            assert_eq!(bind_canonical(&l, &p).find_access(LOAD, &[HINT]), None);
        }
        let mut p = indexed_copy();
        p.reg_r_count = 0;
        assert_eq!(bind_canonical(&l, &p).find_access(LOAD, &[HINT]), None);
        let mut p = indexed_copy();
        p.body[4] = add(3, 6, 2);
        let undeclared = AccessQuery {
            base: rd(6),
            ..LOAD
        };
        assert_eq!(bind_canonical(&l, &p).find_access(undeclared, &[]), None);
    }

    #[test]
    fn require_adjacent_flat_instructions() {
        let l = launch();
        let mut p = indexed_copy();
        p.body.insert(5, add(3, 1, 4));
        assert_eq!(bind_canonical(&l, &p).find_access(LOAD, &[HINT]), None);
        for end in 0..6 {
            let mut p = indexed_copy();
            p.body.truncate(end);
            assert_eq!(bind_canonical(&l, &p).find_access(LOAD, &[HINT]), None);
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
                Some(AccessSite { start: 4, ..FIRST })
            } else {
                None
            };
            assert_eq!(bind_canonical(&l, &p).find_access(LOAD, &[HINT]), expected);
        }
    }

    #[test]
    fn complete_ptx_must_match_before_any_search() {
        let l = launch();
        let p = indexed_copy();
        let mut ptx = encode_ptx(&l, &p).unwrap();
        let bound = bind_ptx(&l, &p, &ptx).unwrap().unwrap();
        // Includes all declarations, the unrelated store, ret and final newline.
        for i in 0..ptx.len() {
            ptx[i] ^= 1;
            assert!(
                bind_ptx(&l, &p, &ptx).unwrap().is_none(),
                "mutation at byte {i}"
            );
            ptx[i] ^= 1;
        }
        assert!(bind_ptx(&l, &p, &ptx[..ptx.len() - 1]).unwrap().is_none());
        ptx.push(b'\n');
        assert!(bind_ptx(&l, &p, &ptx).unwrap().is_none());
        for h in [&[][..], &[HINT][..], &[HINT; MAX_HINTS + 1][..]] {
            assert_eq!(bound.find_access(LOAD, h), Some(FIRST));
        }
    }

    #[test]
    fn stale_candidates_cannot_bind_another_program_or_invent_an_occurrence() {
        let l = launch();
        let mut p = indexed_copy();
        let old = encode_ptx(&l, &p).unwrap();
        let original = bind_ptx(&l, &p, &old).unwrap().unwrap();
        p.body[3] = mul(2, U32Operand::Imm { val: 8 });
        assert!(bind_ptx(&l, &p, &old).unwrap().is_none());
        let revised = bind_canonical(&l, &p);
        let forged = [6, 0, 0, 4, 4, 5];
        for h in [
            &[][..],
            &[HINT, forged],
            &[forged, HINT],
            &[HINT; MAX_HINTS + 1],
        ] {
            let updated = AccessQuery { stride: 8, ..LOAD };
            assert_eq!(original.find_access(LOAD, h), Some(FIRST));
            assert_eq!(original.find_access(updated, h), None);
            assert_eq!(revised.find_access(LOAD, h), None);
            assert_eq!(revised.find_access(updated, h), Some(FIRST));
        }
    }

    #[test]
    fn structural_error_precedes_candidate_search() {
        let mut p = indexed_copy();
        p.body.push(inst(LoadParamU64 {
            dst_rd: rd(0),
            param_id: 2,
        }));
        assert!(matches!(
            bind_ptx(&launch(), &p, b""),
            Err(EmitError::UnknownParamId)
        ));
    }
}
