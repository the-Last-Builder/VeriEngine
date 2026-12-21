//! Rebuild the counted loop with neutral descriptor instructions at the
//! three early synchronization sites. The final commit and drain stay intact.
use super::sites::*;
use super::wait_lowering::*;
use verikernel_model::ir::*;
use verikernel_model::launch::CmpOp;
use verikernel_model::machine::*;
use verikernel_model::satisfaction::*;
use vstd::prelude::*;

verus! {

proof fn lift(old_stmt: KernelStmt, new_stmt: KernelStmt)
    requires
        match (old_stmt, new_stmt) {
            (
                KernelStmt::WhileLtU32 { iv, limit, step, cond_pred, body, .. },
                KernelStmt::WhileLtU32 { iv: i, limit: n, step: s, cond_pred: c, body: b, .. },
            ) => iv == i && limit == n && step == s && cond_pred == c && rewrite(body@, b@),
            _ => false,
        },
    ensures
        rewrite(seq![old_stmt], seq![new_stmt]),
{
    let a = seq![old_stmt];
    let b = seq![new_stmt];
    assert(a.skip(1) =~= Seq::empty());
    assert(b.skip(1) =~= Seq::empty());
    reveal_with_fuel(spec_label_need, 2);
    let (iv, limit, step, cond_pred, body) = (
        old_stmt->WhileLtU32_iv,
        old_stmt->WhileLtU32_limit,
        old_stmt->WhileLtU32_step,
        old_stmt->WhileLtU32_cond_pred,
        old_stmt->WhileLtU32_body,
    );
    let nbody = new_stmt->WhileLtU32_body;
    assert forall|n: nat| replaced(#[trigger] spec_lower_body(a, n), spec_lower_body(b, n)) by {
        broadcast use Seq::add_empty_right;

        let left = seq![
            FlatPtxLine::Label { id: n as u32 },
            FlatPtxLine::Inst {
                inst: KernelInst::SetpU32 {
                    dst_p: cond_pred,
                    op: CmpOp::Lt,
                    lhs_r: iv,
                    rhs_u32: U32Operand::Reg { reg: limit },
                },
            },
            FlatPtxLine::BranchIf { pred: cond_pred, negated: true, target_label: (n + 1) as u32 },
        ];
        let right = seq![
            FlatPtxLine::Inst {
                inst: KernelInst::AddU32 {
                    dst_r: iv,
                    lhs_r: iv,
                    rhs_u32: U32Operand::Imm { val: step },
                },
            },
            FlatPtxLine::Branch { target_label: n as u32 },
            FlatPtxLine::Label { id: (n + 1) as u32 },
        ];
        let x = spec_lower_body(body@, n + 2);
        let y = spec_lower_body(nbody@, n + 2);
        surround(x, y, left, right);
        reveal_with_fuel(spec_lower_body, 2);
        assert(spec_lower_body(a, n) == left + x + right);
        assert(spec_lower_body(b, n) == left + y + right);
    }
}

fn substitute(st: KernelStmt, wait: bool) -> (out: Option<KernelStmt>)
    ensures
        out is Some ==> rewrite(seq![st], seq![out->Some_0]),
{
    let KernelStmt::WhileLtU32 {
        site_id,
        iv,
        limit,
        step,
        cond_pred,
        loop_state_u32,
        loop_state_f32,
        body,
    } = st else {
        return None;
    };
    let mut a = body;
    let mut j = 0;
    while j < a.len()
        invariant
            j <= a@.len(),
            a@ == body@,
            st == (KernelStmt::WhileLtU32 {
                site_id,
                iv,
                limit,
                step,
                cond_pred,
                loop_state_u32,
                loop_state_f32,
                body,
            }),
        decreases a@.len() - j,
    {
        if let KernelStmt::Inst { site_id: site, inst } = &a[j] {
            let selected = if wait {
                matches!(inst,KernelInst::WgmmaWaitGroup{max_pending:1})
            } else {
                matches!(inst,KernelInst::WgmmaCommitGroup)
            };
            if !selected {
                j += 1;
                continue;
            }
            let back = if wait {
                2usize
            } else {
                1usize
            };
            if j < back {
                return None;
            }
            let KernelStmt::Inst { inst: KernelInst::WgmmaMmaAsyncSsBf16 { desc_a, .. }, .. } = &a[j
                - back] else {
                return None;
            };
            let r = *desc_a;
            let new = KernelStmt::Inst {
                site_id: *site,
                inst: KernelInst::AddU64Imm { dst_rd: r, lhs_rd: r, imm64: 0 },
            };
            let ghost prev = a@[j as int];
            a.set(j, new);
            proof {
                let x = seq![prev];
                let y = seq![new];
                assert(x.skip(1) =~= Seq::empty());
                assert(y.skip(1) =~= Seq::empty());
                reveal_with_fuel(spec_label_need, 2);
                assert forall|n: nat|
                    replaced(#[trigger] spec_lower_body(x, n), spec_lower_body(y, n)) by {
                    reveal_with_fuel(spec_lower_body, 2);
                    assert(spec_lower_body(x, n)[0] == wait_one_line() || spec_lower_body(x, n)[0]
                        == commit());
                    assert(spec_lower_body(y, n) =~= spec_lower_body(x, n).update(0, identity(r)));
                }
                replace(body@, a@, j as int);
            }
            let res = KernelStmt::WhileLtU32 {
                site_id,
                iv,
                limit,
                step,
                cond_pred,
                loop_state_u32,
                loop_state_f32,
                body: a,
            };
            proof {
                lift(st, res);
            }
            return Some(res);
        }
        j += 1;
    }
    None
}

fn once(p: KernelProgram, wait: bool) -> (out: Option<KernelProgram>)
    ensures
        out is Some ==> {
            let q = out->Some_0;
            &&& q == KernelProgram { body: q.body, ..p }
            &&& replaced(kernel_lines(&p), kernel_lines(&q))
        },
{
    let mut q = p;
    let mut i = 0;
    while i < q.body.len()
        invariant
            i <= q.body@.len(),
            p == q,
        decreases q.body@.len() - i,
    {
        if matches!(&q.body[i],KernelStmt::WhileLtU32{..}) {
            let st = q.body.remove(i);
            let next = substitute(st, wait)?;
            q.body.insert(i, next);
            proof {
                assert(q.body@ =~= p.body@.update(i as int, next));
                replace(p.body@, q.body@, i as int);
                let a = spec_lower_body(p.body@, 1);
                let b = spec_lower_body(q.body@, 1);
                surround(a, b, seq![], seq![FlatPtxLine::Ret]);
                assert(seq![] + a =~= a);
                assert(seq![] + b =~= b);
            }
            return Some(q);
        }
        i += 1;
    }
    None
}

pub(super) fn reference(p: KernelProgram) -> (out: Option<KernelProgram>)
    ensures
        out is Some ==> {
            let q = out->Some_0;
            &&& q == KernelProgram { body: q.body, ..p }
            &&& replaced(kernel_lines(&p), kernel_lines(&q))
        },
{
    let a = once(p, true)?;
    let b = once(a, false)?;
    let q = once(b, false)?;
    proof {
        compose(kernel_lines(&p), kernel_lines(&a), kernel_lines(&b));
        compose(kernel_lines(&p), kernel_lines(&b), kernel_lines(&q));
    }
    Some(q)
}

} // verus!
