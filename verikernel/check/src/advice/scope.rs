//! Recursive scope, definition, loop-containment, and recurrence-prefix
//! predicates over structured `KernelStmt` trees (`If`, `WhileLtU32`,
//! `warpgroup_specialize`, and `MbarrierRing::{producer_loop, consumer_loop}`).
use verikernel_format::hint::HintScope;
use verikernel_model::ir::{KernelInst::*, KernelProgram, KernelStmt, Reg32, RegF32};
use vstd::prelude::*;

verus! {

/// Top-level F32 results include each MMA destination and each loop exit carry.
pub open spec fn defines(stmt: KernelStmt, result: RegF32) -> bool {
    match stmt {
        KernelStmt::Inst {
            inst: MovF32 { dst_f, .. }
            | AddRnF32 { dst_f, .. }
            | SubRnF32 { dst_f, .. }
            | MulRnF32 { dst_f, .. }
            | FmaRnF32 { dst_f, .. }
            | MaxF32 { dst_f, .. }
            | SelpF32 { dst_f, .. }
            | Ex2ApproxF32 { dst_f, .. }
            | RcpApproxFtzF32 { dst_f, .. }
            | ShflSyncBflyF32 { dst_f, .. }
            | LdGlobalF32 { dst_f, .. }
            | LdGlobalBf16ToF32 { dst_f, .. },
            ..
        } => dst_f == result,
        KernelStmt::Inst { inst: MmaSyncBf16M16N8K16 { d_f4, .. }, .. } => {
            d_f4[0] == result || d_f4[1] == result || d_f4[2] == result || d_f4[3] == result
        },
        KernelStmt::Inst {
            inst: WgmmaMmaAsyncSsBf16 { d_regs, .. }
            | WgmmaMmaAsyncRsBf16 { d_regs, .. },
            ..
        } => d_regs@.contains(result),
        KernelStmt::WhileLtU32 { loop_state_f32, .. } => loop_state_f32@.contains(result),
        _ => false,
    }
}

/// Whether `result` is defined by `stmt` or any statement nested inside `stmt`.
pub open spec fn stmt_defines_in_subtree(stmt: KernelStmt, result: RegF32) -> bool
    decreases stmt,
{
    match stmt {
        KernelStmt::Inst { .. } => defines(stmt, result),
        KernelStmt::If { then_body, else_body, .. } => {
            stmts_define_prefix(then_body@, then_body@.len(), result) || stmts_define_prefix(
                else_body@,
                else_body@.len(),
                result,
            )
        },
        KernelStmt::WhileLtU32 { body, .. } => {
            defines(stmt, result) || stmts_define_prefix(body@, body@.len(), result)
        },
    }
}

pub open spec fn stmts_define_prefix(stmts: Seq<KernelStmt>, n: nat, result: RegF32) -> bool
    decreases stmts, n,
{
    if n == 0 || n > stmts.len() {
        false
    } else {
        stmt_defines_in_subtree(stmts[(n - 1) as int], result) || stmts_define_prefix(
            stmts,
            (n - 1) as nat,
            result,
        )
    }
}

pub open spec fn stmts_define_in_subtree(stmts: Seq<KernelStmt>, result: RegF32) -> bool {
    stmts_define_prefix(stmts, stmts.len(), result)
}

/// Scoped F32 definition rule:
/// - `LoopHeader` requires a declared loop carry on the loop statement itself.
/// - `TopLevel` allows top-level defining instructions, top-level loop exit carries,
///   and definitions nested inside a top-level `If` (such as `warpgroup_specialize`).
/// - `LoopBody` allows direct body definitions as well as definitions inside a
///   nested `If` or nested `WhileLtU32` at `body_statement`.
pub open spec fn scoped_defines(stmt: KernelStmt, scope: HintScope, result: RegF32) -> bool {
    match scope {
        HintScope::LoopHeader { .. } => defines(stmt, result),
        HintScope::TopLevel => match stmt {
            KernelStmt::If { then_body, else_body, .. } => {
                stmts_define_in_subtree(then_body@, result) || stmts_define_in_subtree(
                    else_body@,
                    result,
                )
            },
            _ => defines(stmt, result),
        },
        HintScope::LoopBody { .. } => stmt_defines_in_subtree(stmt, result),
    }
}

/// Whether `stmt` is a counted loop or a branch tree containing a counted loop.
pub open spec fn stmt_contains_loop(stmt: KernelStmt) -> bool
    decreases stmt,
{
    match stmt {
        KernelStmt::WhileLtU32 { .. } => true,
        KernelStmt::If { then_body, else_body, .. } => {
            stmts_contain_loop_prefix(then_body@, then_body@.len()) || stmts_contain_loop_prefix(
                else_body@,
                else_body@.len(),
            )
        },
        KernelStmt::Inst { .. } => false,
    }
}

pub open spec fn stmts_contain_loop_prefix(stmts: Seq<KernelStmt>, n: nat) -> bool
    decreases stmts, n,
{
    if n == 0 || n > stmts.len() {
        false
    } else {
        stmt_contains_loop(stmts[(n - 1) as int]) || stmts_contain_loop_prefix(
            stmts,
            (n - 1) as nat,
        )
    }
}

pub open spec fn stmts_contain_loop(stmts: Seq<KernelStmt>) -> bool {
    stmts_contain_loop_prefix(stmts, stmts.len())
}

/// Whether `stmt` contains a counted loop with induction variable `iv` whose
/// carries or body define `result`.
pub open spec fn stmt_has_loop_iv_defining(stmt: KernelStmt, iv: Reg32, result: RegF32) -> bool
    decreases stmt,
{
    match stmt {
        KernelStmt::WhileLtU32 { iv: loop_iv, body, .. } => {
            (loop_iv == iv && stmt_defines_in_subtree(stmt, result))
                || stmts_have_loop_iv_defining_prefix(body@, body@.len(), iv, result)
        },
        KernelStmt::If { then_body, else_body, .. } => {
            stmts_have_loop_iv_defining_prefix(then_body@, then_body@.len(), iv, result)
                || stmts_have_loop_iv_defining_prefix(else_body@, else_body@.len(), iv, result)
        },
        KernelStmt::Inst { .. } => false,
    }
}

pub open spec fn stmts_have_loop_iv_defining_prefix(
    stmts: Seq<KernelStmt>,
    n: nat,
    iv: Reg32,
    result: RegF32,
) -> bool
    decreases stmts, n,
{
    if n == 0 || n > stmts.len() {
        false
    } else {
        stmt_has_loop_iv_defining(stmts[(n - 1) as int], iv, result)
            || stmts_have_loop_iv_defining_prefix(stmts, (n - 1) as nat, iv, result)
    }
}

pub open spec fn stmts_have_loop_iv_defining(
    stmts: Seq<KernelStmt>,
    iv: Reg32,
    result: RegF32,
) -> bool {
    stmts_have_loop_iv_defining_prefix(stmts, stmts.len(), iv, result)
}

/// Validity of `TargetSlice::RecurrencePrefix { iv }` at `(stmt, scope)`.
pub open spec fn scoped_prefix_valid(
    program: &KernelProgram,
    stmt: KernelStmt,
    scope: HintScope,
    iv: Reg32,
    result: RegF32,
) -> bool {
    match scope {
        HintScope::LoopHeader { .. } => match stmt {
            KernelStmt::WhileLtU32 { iv: loop_iv, .. } => loop_iv == iv,
            _ => false,
        },
        HintScope::TopLevel => match stmt {
            KernelStmt::WhileLtU32 { iv: loop_iv, .. } => loop_iv == iv,
            KernelStmt::If { then_body, else_body, .. } => {
                stmts_have_loop_iv_defining(then_body@, iv, result) || stmts_have_loop_iv_defining(
                    else_body@,
                    iv,
                    result,
                )
            },
            KernelStmt::Inst { .. } => false,
        },
        HintScope::LoopBody { loop_statement, .. } => {
            (loop_statement < program.body@.len() && match program.body@[loop_statement as int] {
                KernelStmt::WhileLtU32 { iv: outer_iv, .. } => outer_iv == iv,
                _ => false,
            }) || stmt_has_loop_iv_defining(stmt, iv, result)
        },
    }
}

pub open spec fn stmt_at_spec(program: &KernelProgram, statement: u32, scope: HintScope) -> Option<
    KernelStmt,
> {
    match scope {
        HintScope::TopLevel => if statement < program.body@.len() {
            Some(program.body@[statement as int])
        } else {
            None
        },
        HintScope::LoopHeader { loop_statement } => if statement == loop_statement && loop_statement
            < program.body@.len() && program.body@[loop_statement as int] is WhileLtU32 {
            Some(program.body@[loop_statement as int])
        } else {
            None
        },
        HintScope::LoopBody { loop_statement, body_statement } => if statement == body_statement
            && loop_statement < program.body@.len() {
            match program.body@[loop_statement as int] {
                KernelStmt::WhileLtU32 { body, .. } => if body_statement < body@.len() {
                    Some(body@[body_statement as int])
                } else {
                    None
                },
                _ => None,
            }
        } else {
            None
        },
    }
}

pub(super) fn destination(d: &[RegF32], result: RegF32) -> (found: bool)
    ensures
        found == d@.contains(result),
{
    let mut i = 0;
    while i < d.len()
        invariant
            i <= d.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] d[j] != result,
        decreases d.len() - i,
    {
        if d[i].id == result.id {
            return true;
        }
        i += 1;
    }
    false
}

pub(super) fn stmt_defines(stmt: &KernelStmt, result: RegF32) -> (ok: bool)
    ensures
        ok == defines(*stmt, result),
{
    match stmt {
        KernelStmt::Inst {
            inst: MovF32 { dst_f, .. }
            | AddRnF32 { dst_f, .. }
            | SubRnF32 { dst_f, .. }
            | MulRnF32 { dst_f, .. }
            | FmaRnF32 { dst_f, .. }
            | MaxF32 { dst_f, .. }
            | SelpF32 { dst_f, .. }
            | Ex2ApproxF32 { dst_f, .. }
            | RcpApproxFtzF32 { dst_f, .. }
            | ShflSyncBflyF32 { dst_f, .. }
            | LdGlobalF32 { dst_f, .. }
            | LdGlobalBf16ToF32 { dst_f, .. },
            ..
        } => dst_f.id == result.id,
        KernelStmt::Inst { inst: MmaSyncBf16M16N8K16 { d_f4, .. }, .. } => {
            d_f4[0].id == result.id || d_f4[1].id == result.id || d_f4[2].id == result.id
                || d_f4[3].id == result.id
        },
        KernelStmt::Inst {
            inst: WgmmaMmaAsyncSsBf16 { d_regs, .. }
            | WgmmaMmaAsyncRsBf16 { d_regs, .. },
            ..
        } => destination(d_regs.as_slice(), result),
        KernelStmt::WhileLtU32 { loop_state_f32, .. } => destination(
            loop_state_f32.as_slice(),
            result,
        ),
        _ => false,
    }
}

fn check_stmt_defines_in_subtree(stmt: &KernelStmt, result: RegF32) -> (ok: bool)
    ensures
        ok == stmt_defines_in_subtree(*stmt, result),
    decreases *stmt,
{
    match stmt {
        KernelStmt::Inst { .. } => stmt_defines(stmt, result),
        KernelStmt::If { then_body, else_body, .. } => {
            check_stmts_define_in_subtree(then_body.as_slice(), result)
                || check_stmts_define_in_subtree(else_body.as_slice(), result)
        },
        KernelStmt::WhileLtU32 { body, .. } => {
            stmt_defines(stmt, result) || check_stmts_define_in_subtree(body.as_slice(), result)
        },
    }
}

fn check_stmts_define_in_subtree(stmts: &[KernelStmt], result: RegF32) -> (ok: bool)
    ensures
        ok == stmts_define_in_subtree(stmts@, result),
    decreases stmts@,
{
    let mut i = stmts.len();
    while i > 0
        invariant
            i <= stmts.len(),
            stmts_define_prefix(stmts@, stmts@.len(), result) == stmts_define_prefix(
                stmts@,
                i as nat,
                result,
            ),
        decreases i,
    {
        i -= 1;
        if check_stmt_defines_in_subtree(&stmts[i], result) {
            return true;
        }
    }
    false
}

pub(super) fn check_scoped_defines(stmt: &KernelStmt, scope: HintScope, result: RegF32) -> (ok:
    bool)
    ensures
        ok == scoped_defines(*stmt, scope, result),
{
    match scope {
        HintScope::LoopHeader { .. } => stmt_defines(stmt, result),
        HintScope::TopLevel => match stmt {
            KernelStmt::If { then_body, else_body, .. } => {
                check_stmts_define_in_subtree(then_body.as_slice(), result)
                    || check_stmts_define_in_subtree(else_body.as_slice(), result)
            },
            _ => stmt_defines(stmt, result),
        },
        HintScope::LoopBody { .. } => check_stmt_defines_in_subtree(stmt, result),
    }
}

pub(super) fn check_stmt_contains_loop(stmt: &KernelStmt) -> (ok: bool)
    ensures
        ok == stmt_contains_loop(*stmt),
    decreases *stmt,
{
    match stmt {
        KernelStmt::WhileLtU32 { .. } => true,
        KernelStmt::If { then_body, else_body, .. } => {
            check_stmts_contain_loop(then_body.as_slice()) || check_stmts_contain_loop(
                else_body.as_slice(),
            )
        },
        KernelStmt::Inst { .. } => false,
    }
}

fn check_stmts_contain_loop(stmts: &[KernelStmt]) -> (ok: bool)
    ensures
        ok == stmts_contain_loop(stmts@),
    decreases stmts@,
{
    let mut i = stmts.len();
    while i > 0
        invariant
            i <= stmts.len(),
            stmts_contain_loop_prefix(stmts@, stmts@.len()) == stmts_contain_loop_prefix(
                stmts@,
                i as nat,
            ),
        decreases i,
    {
        i -= 1;
        if check_stmt_contains_loop(&stmts[i]) {
            return true;
        }
    }
    false
}

fn check_stmt_has_loop_iv_defining(stmt: &KernelStmt, iv: Reg32, result: RegF32) -> (ok: bool)
    ensures
        ok == stmt_has_loop_iv_defining(*stmt, iv, result),
    decreases *stmt,
{
    match stmt {
        KernelStmt::WhileLtU32 { iv: loop_iv, body, .. } => {
            (loop_iv.id == iv.id && check_stmt_defines_in_subtree(stmt, result))
                || check_stmts_have_loop_iv_defining(body.as_slice(), iv, result)
        },
        KernelStmt::If { then_body, else_body, .. } => {
            check_stmts_have_loop_iv_defining(then_body.as_slice(), iv, result)
                || check_stmts_have_loop_iv_defining(else_body.as_slice(), iv, result)
        },
        KernelStmt::Inst { .. } => false,
    }
}

fn check_stmts_have_loop_iv_defining(stmts: &[KernelStmt], iv: Reg32, result: RegF32) -> (ok: bool)
    ensures
        ok == stmts_have_loop_iv_defining(stmts@, iv, result),
    decreases stmts@,
{
    let mut i = stmts.len();
    while i > 0
        invariant
            i <= stmts.len(),
            stmts_have_loop_iv_defining_prefix(stmts@, stmts@.len(), iv, result)
                == stmts_have_loop_iv_defining_prefix(stmts@, i as nat, iv, result),
        decreases i,
    {
        i -= 1;
        if check_stmt_has_loop_iv_defining(&stmts[i], iv, result) {
            return true;
        }
    }
    false
}

pub(super) fn check_scoped_prefix(
    program: &KernelProgram,
    stmt: &KernelStmt,
    scope: HintScope,
    iv: Reg32,
    result: RegF32,
) -> (ok: bool)
    ensures
        ok == scoped_prefix_valid(program, *stmt, scope, iv, result),
{
    match scope {
        HintScope::LoopHeader { .. } => match stmt {
            KernelStmt::WhileLtU32 { iv: loop_iv, .. } => loop_iv.id == iv.id,
            _ => false,
        },
        HintScope::TopLevel => match stmt {
            KernelStmt::WhileLtU32 { iv: loop_iv, .. } => loop_iv.id == iv.id,
            KernelStmt::If { then_body, else_body, .. } => {
                check_stmts_have_loop_iv_defining(then_body.as_slice(), iv, result)
                    || check_stmts_have_loop_iv_defining(else_body.as_slice(), iv, result)
            },
            KernelStmt::Inst { .. } => false,
        },
        HintScope::LoopBody { loop_statement, .. } => {
            let lpc = loop_statement as usize;
            let outer_ok = lpc < program.body.len() && match &program.body[lpc] {
                KernelStmt::WhileLtU32 { iv: outer_iv, .. } => outer_iv.id == iv.id,
                _ => false,
            };
            outer_ok || check_stmt_has_loop_iv_defining(stmt, iv, result)
        },
    }
}

pub(super) fn resolve_stmt(program: &KernelProgram, statement: u32, scope: HintScope) -> (out:
    Option<&KernelStmt>)
    ensures
        match out {
            Some(s) => stmt_at_spec(program, statement, scope) == Some(*s),
            None => stmt_at_spec(program, statement, scope) is None,
        },
{
    match scope {
        HintScope::TopLevel => {
            let pc = statement as usize;
            if pc < program.body.len() {
                Some(&program.body[pc])
            } else {
                None
            }
        },
        HintScope::LoopHeader { loop_statement } => {
            let lpc = loop_statement as usize;
            if statement != loop_statement || lpc >= program.body.len() {
                return None;
            }
            if matches!(program.body[lpc], KernelStmt::WhileLtU32 { .. }) {
                Some(&program.body[lpc])
            } else {
                None
            }
        },
        HintScope::LoopBody { loop_statement, body_statement } => {
            let lpc = loop_statement as usize;
            let bpc = body_statement as usize;
            if statement != body_statement || lpc >= program.body.len() {
                return None;
            }
            match &program.body[lpc] {
                KernelStmt::WhileLtU32 { body, .. } => {
                    if bpc < body.len() {
                        Some(&body[bpc])
                    } else {
                        None
                    }
                },
                _ => None,
            }
        },
    }
}

pub(super) fn scope_eq(a: HintScope, b: HintScope) -> (eq: bool)
    ensures
        eq == (a == b),
{
    match (a, b) {
        (HintScope::TopLevel, HintScope::TopLevel) => true,
        (
            HintScope::LoopHeader { loop_statement: x },
            HintScope::LoopHeader { loop_statement: y },
        ) => x == y,
        (
            HintScope::LoopBody { loop_statement: lx, body_statement: bx },
            HintScope::LoopBody { loop_statement: ly, body_statement: by },
        ) => lx == ly && bx == by,
        _ => false,
    }
}

} // verus!
