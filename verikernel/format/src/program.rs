//! Frozen `KernelProgram` v1. The tree, source sites, register banks and typed
//! operand positions are structural data, independent of PTX lowering or validity.
mod instruction;
mod operands;

use crate::emit::MAX_STMT_DEPTH;
use crate::wire::*;
use instruction::*;
use operands::*;
use verikernel_model::ir::*;
use verikernel_model::machine::*;
use vstd::prelude::*;

verus! {

pub open spec fn stmt(v: KernelStmt, t: Seq<u8>) -> Seq<u8>
    decreases v,
{
    match v {
        KernelStmt::Inst { site_id, inst } => tag(0, word(site_id, instruction(inst, t))),
        KernelStmt::If { site_id, cond, then_body, else_body } => tag(
            1,
            word(site_id, word(cond.id, statements(then_body@, statements(else_body@, t)))),
        ),
        KernelStmt::WhileLtU32 {
            site_id,
            iv,
            limit,
            step,
            cond_pred,
            loop_state_u32,
            loop_state_f32,
            body,
        } => {
            let state = regs(loop_state_u32@, floats(loop_state_f32@, statements(body@, t)));
            tag(
                2,
                word(site_id, word(iv.id, word(limit.id, word(step, word(cond_pred.id, state))))),
            )
        },
    }
}

// Recursion on actual subtrees, not the capacity budget. Thus the byte
// specification does not cut off subtrees even for an over-depth input.
pub open spec fn contents(v: Seq<KernelStmt>, t: Seq<u8>) -> Seq<u8>
    decreases v, 0nat,
{
    if v.len() == 0 {
        t
    } else {
        stmt(v[0], contents(v.skip(1), t))
    }
}

pub open spec fn statements(v: Seq<KernelStmt>, t: Seq<u8>) -> Seq<u8>
    decreases v, 1nat,
{
    word(v.len() as u32, contents(v, t))
}

proof fn contents_items(v: Seq<KernelStmt>, t: Seq<u8>)
    ensures
        contents(v, t) == items(v, |x: KernelStmt, s: Seq<u8>| stmt(x, s), t),
    decreases v.len(),
{
    if v.len() != 0 {
        contents_items(v.skip(1), t);
    }
}

pub open spec fn valid_stmt(v: KernelStmt, depth: u32) -> bool
    decreases v,
{
    match v {
        KernelStmt::Inst { inst, .. } => valid_inst(inst),
        KernelStmt::If { then_body, else_body, .. } => depth > 0 && valid_body(
            then_body@,
            (depth - 1) as u32,
        ) && valid_body(else_body@, (depth - 1) as u32),
        KernelStmt::WhileLtU32 { loop_state_u32, loop_state_f32, body, .. } => depth > 0
            && loop_state_u32@.len() <= MAX_BYTES && loop_state_f32@.len() <= MAX_BYTES
            && valid_body(body@, (depth - 1) as u32),
    }
}

pub open spec fn valid_body(v: Seq<KernelStmt>, depth: u32) -> bool
    decreases v,
{
    &&& v.len() <= MAX_BYTES
    &&& forall|i: int| 0 <= i < v.len() ==> valid_stmt(v[i], depth)
}

pub open spec fn same_stmt(v: KernelStmt, w: KernelStmt) -> bool
    decreases v,
{
    match v {
        KernelStmt::Inst { site_id, inst } => w is Inst && site_id == w->Inst_site_id
            && spec_inst_value(inst) == spec_inst_value(w->Inst_inst),
        KernelStmt::If { site_id, cond, then_body, else_body } => w is If && site_id
            == w->If_site_id && cond == w->If_cond && same_body(then_body@, w->If_then_body@)
            && same_body(else_body@, w->If_else_body@),
        KernelStmt::WhileLtU32 {
            site_id,
            iv,
            limit,
            step,
            cond_pred,
            loop_state_u32,
            loop_state_f32,
            body,
        } => {
            &&& w is WhileLtU32
            &&& site_id == w->WhileLtU32_site_id
            &&& iv == w->WhileLtU32_iv
            &&& limit == w->WhileLtU32_limit
            &&& step == w->WhileLtU32_step
            &&& cond_pred == w->WhileLtU32_cond_pred
            &&& loop_state_u32@ == w->WhileLtU32_loop_state_u32@
            &&& loop_state_f32@ == w->WhileLtU32_loop_state_f32@
            &&& same_body(body@, w->WhileLtU32_body@)
        },
    }
}

pub open spec fn same_body(v: Seq<KernelStmt>, w: Seq<KernelStmt>) -> bool
    decreases v,
{
    &&& v.len() == w.len()
    &&& forall|i: int| 0 <= i < v.len() ==> same_stmt(v[i], w[i])
}

fn put_stmt(out: &mut Vec<u8>, v: &KernelStmt, depth: u32, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, stmt(*v, t), t, valid_stmt(*v, depth), r.is_ok()),
    decreases depth, 0nat,
{
    match v {
        KernelStmt::Inst { site_id, inst } => {
            let ghost data = instruction(*inst, t);
            put_tag(out, 0, Ghost(word(*site_id, data)))?;
            put_word(out, *site_id, Ghost(data))?;
            put_inst(out, inst, Ghost(t))
        },
        KernelStmt::If { site_id, cond, then_body, else_body } => {
            if depth == 0 {
                return Err(WireError::Capacity);
            }
            let ghost other = statements(else_body@, t);
            let ghost branches = statements(then_body@, other);
            let ghost condition = word(cond.id, branches);
            put_tag(out, 1, Ghost(word(*site_id, condition)))?;
            put_word(out, *site_id, Ghost(condition))?;
            put_word(out, cond.id, Ghost(branches))?;
            put_body(out, then_body, depth - 1, Ghost(other))?;
            put_body(out, else_body, depth - 1, Ghost(t))
        },
        KernelStmt::WhileLtU32 {
            site_id,
            iv,
            limit,
            step,
            cond_pred,
            loop_state_u32,
            loop_state_f32,
            body,
        } => {
            if depth == 0 {
                return Err(WireError::Capacity);
            }
            let ghost children = statements(body@, t);
            let ghost f = floats(loop_state_f32@, children);
            let ghost state = regs(loop_state_u32@, f);
            let ghost pred = word(cond_pred.id, state);
            let ghost increment = word(*step, pred);
            let ghost bound = word(limit.id, increment);
            let ghost counter = word(iv.id, bound);
            put_tag(out, 2, Ghost(word(*site_id, counter)))?;
            put_word(out, *site_id, Ghost(counter))?;
            put_word(out, iv.id, Ghost(bound))?;
            put_word(out, limit.id, Ghost(increment))?;
            put_word(out, *step, Ghost(pred))?;
            put_word(out, cond_pred.id, Ghost(state))?;
            put_regs(out, loop_state_u32, Ghost(f))?;
            put_floats(out, loop_state_f32, Ghost(children))?;
            put_body(out, body, depth - 1, Ghost(t))
        },
    }
}

fn put_body(out: &mut Vec<u8>, v: &[KernelStmt], depth: u32, Ghost(t): Ghost<Seq<u8>>) -> (r:
    Result<(), WireError>)
    ensures
        written(old(out)@, final(out)@, statements(v@, t), t, valid_body(v@, depth), r.is_ok()),
    decreases depth, 1nat,
{
    proof {
        contents_items(v@, t);
    }
    let ghost f = |x: KernelStmt, s: Seq<u8>| stmt(x, s);
    put_count(out, v.len(), Ghost(items(v@, f, t)))?;
    let mut i = 0;
    assert(v@.skip(0) =~= v@);
    while i < v.len()
        invariant
            f == (|x: KernelStmt, s: Seq<u8>| stmt(x, s)),
            i <= v.len() <= MAX_BYTES,
            out@.len() <= MAX_BYTES,
            old(out)@ + statements(v@, t) == out@ + items(v@.skip(i as int), f, t),
            forall|j: int| 0 <= j < i ==> valid_stmt(v@[j], depth),
        decreases v.len() - i,
    {
        proof {
            next_item(v@, i as int, f, t);
        }
        put_stmt(out, &v[i], depth, Ghost(items(v@.skip(i + 1), f, t)))?;
        i += 1;
    }
    Ok(())
}

fn get_stmt(s: &[u8], depth: u32) -> (r: Result<(KernelStmt, &[u8]), WireError>)
    ensures
        r is Ok ==> valid_stmt(r->Ok_0.0, depth) && s@ == stmt(r->Ok_0.0, r->Ok_0.1@),
        forall|v: KernelStmt, t: Seq<u8>|
            valid_stmt(v, depth) && s@ == #[trigger] stmt(v, t) ==> r is Ok && same_stmt(
                v,
                r->Ok_0.0,
            ) && r->Ok_0.1@ == t,
    decreases depth, 0nat,
{
    let ghost input = s@;
    let (kind, s) = get_tag(s)?;
    let (site_id, s) = get_word(s)?;
    match kind {
        0 => {
            let (inst, s) = get_inst(s)?;
            Ok((KernelStmt::Inst { site_id, inst }, s))
        },
        1 => {
            if depth == 0 {
                return Err(WireError::Capacity);
            }
            let (id, s) = get_word(s)?;
            assert forall|v: KernelStmt, t: Seq<u8>|
                valid_stmt(v, depth) && input == #[trigger] stmt(v, t) implies {
                &&& v is If
                &&& valid_body(v->If_then_body@, (depth - 1) as u32)
                &&& valid_body(v->If_else_body@, (depth - 1) as u32)
                &&& s@ == statements(v->If_then_body@, statements(v->If_else_body@, t))
            } by {}
            let (then_body, s) = get_body(s, depth - 1)?;
            assert forall|v: KernelStmt, t: Seq<u8>|
                valid_stmt(v, depth) && input == #[trigger] stmt(v, t) implies {
                &&& same_body(v->If_then_body@, then_body@)
                &&& s@ == statements(v->If_else_body@, t)
            } by {}
            let (else_body, s) = get_body(s, depth - 1)?;
            assert forall|v: KernelStmt, t: Seq<u8>|
                valid_stmt(v, depth) && input == #[trigger] stmt(v, t) implies same_body(
                v->If_else_body@,
                else_body@,
            ) && s@ == t by {}
            Ok((KernelStmt::If { site_id, cond: Pred { id }, then_body, else_body }, s))
        },
        2 => {
            if depth == 0 {
                return Err(WireError::Capacity);
            }
            let (iv, s) = get_word(s)?;
            let (limit, s) = get_word(s)?;
            let (step, s) = get_word(s)?;
            let (cond_pred, s) = get_word(s)?;
            let (loop_state_u32, s) = get_regs(s)?;
            let (loop_state_f32, s) = get_floats(s)?;
            assert forall|v: KernelStmt, t: Seq<u8>|
                valid_stmt(v, depth) && input == #[trigger] stmt(v, t) implies {
                &&& v is WhileLtU32
                &&& valid_body(v->WhileLtU32_body@, (depth - 1) as u32)
                &&& s@ == statements(v->WhileLtU32_body@, t)
            } by {}
            let (body, s) = get_body(s, depth - 1)?;
            assert forall|v: KernelStmt, t: Seq<u8>|
                valid_stmt(v, depth) && input == #[trigger] stmt(v, t) implies same_body(
                v->WhileLtU32_body@,
                body@,
            ) && s@ == t by {}
            Ok(
                (
                    KernelStmt::WhileLtU32 {
                        site_id,
                        iv: Reg32 { id: iv },
                        limit: Reg32 { id: limit },
                        step,
                        cond_pred: Pred { id: cond_pred },
                        loop_state_u32,
                        loop_state_f32,
                        body,
                    },
                    s,
                ),
            )
        },
        _ => Err(WireError::InvalidTag),
    }
}

fn get_body(s: &[u8], depth: u32) -> (r: Result<(Vec<KernelStmt>, &[u8]), WireError>)
    ensures
        r is Ok ==> valid_body(r->Ok_0.0@, depth) && s@ == statements(r->Ok_0.0@, r->Ok_0.1@),
        forall|v: Seq<KernelStmt>, t: Seq<u8>|
            valid_body(v, depth) && s@ == #[trigger] statements(v, t) ==> r is Ok && same_body(
                v,
                r->Ok_0.0@,
            ) && r->Ok_0.1@ == t,
    decreases depth, 1nat,
{
    let ghost f = |x: KernelStmt, s: Seq<u8>| stmt(x, s);
    let (n, body) = get_count(s)?;
    assert forall|v: Seq<KernelStmt>, t: Seq<u8>|
        valid_body(v, depth) && s@ == #[trigger] statements(v, t) implies v.len() == n && body@
        == items(v, f, t) by {
        assert(s@ == word(v.len() as u32, contents(v, t)));
        contents_items(v, t);
    }
    let mut rest = body;
    let mut out = Vec::<KernelStmt>::new();
    assert forall|v: Seq<KernelStmt>| #[trigger] v.skip(0) == v by {
        assert(v.skip(0) =~= v);
    }
    while out.len() < n
        invariant
            f == (|x: KernelStmt, s: Seq<u8>| stmt(x, s)),
            out@.len() <= n <= MAX_BYTES,
            s@ == word(n as u32, body@),
            body@ == items(out@, f, rest@),
            forall|j: int| 0 <= j < out@.len() ==> valid_stmt(out@[j], depth),
            forall|v: Seq<KernelStmt>, t: Seq<u8>|
                valid_body(v, depth) && s@ == #[trigger] statements(v, t) ==> {
                    &&& v.len() == n
                    &&& rest@ == items(v.skip(out@.len() as int), f, t)
                    &&& forall|j: int| 0 <= j < out@.len() ==> same_stmt(v[j], out@[j])
                },
        decreases n - out.len(),
    {
        let ghost prev = out@;
        assert forall|v: Seq<KernelStmt>, t: Seq<u8>|
            valid_body(v, depth) && s@ == #[trigger] statements(v, t) implies rest@ == stmt(
            v[prev.len() as int],
            items(v.skip(prev.len() as int + 1), f, t),
        ) by {
            next_item(v, prev.len() as int, f, t);
        }
        let (x, tail) = get_stmt(rest, depth)?;
        proof {
            push_item(prev, x, f, tail@);
        }
        out.push(x);
        rest = tail;
    }
    proof {
        contents_items(out@, rest@);
    }
    Ok((out, rest))
}

/// Object 'P', version 1. The five register-bank counts precede a counted
/// sequence of statements. Branch and loop bodies use the same framing.
pub open spec fn program_bytes(p: KernelProgram) -> Seq<u8> {
    let body = statements(p.body@, seq![]);
    let tail = word(p.reg_r_count, word(p.reg_rd_count, word(p.reg_f_count, body)));
    tag(b'P', tag(1, word(p.reg_p_count, word(p.reg_h_count, tail))))
}

pub open spec fn program_capacity(p: KernelProgram) -> bool {
    valid_body(p.body@, MAX_STMT_DEPTH) && program_bytes(p).len() <= MAX_BYTES
}

pub open spec fn canonical_program(p: KernelProgram, bytes: Seq<u8>) -> bool {
    program_capacity(p) && bytes == program_bytes(p)
}

/// Structural equality including site IDs, loop annotations, operand order
/// and all instruction metadata, but not Vec allocations or spare capacity.
pub open spec fn same_program(p: KernelProgram, q: KernelProgram) -> bool {
    &&& p.reg_p_count == q.reg_p_count
    &&& p.reg_h_count == q.reg_h_count
    &&& p.reg_r_count == q.reg_r_count
    &&& p.reg_rd_count == q.reg_rd_count
    &&& p.reg_f_count == q.reg_f_count
    &&& same_body(p.body@, q.body@)
}

/// Freeze exactly the programs fitting the wire and structured nesting limits.
pub fn freeze_program(p: &KernelProgram) -> (r: Result<Vec<u8>, WireError>)
    ensures
        r.is_ok() == program_capacity(*p),
        r is Ok ==> canonical_program(*p, r->Ok_0@),
{
    let mut out = Vec::new();
    let ghost t = Seq::<u8>::empty();
    let ghost body = statements(p.body@, t);
    let ghost f = word(p.reg_f_count, body);
    let ghost rd = word(p.reg_rd_count, f);
    let ghost r = word(p.reg_r_count, rd);
    let ghost h = word(p.reg_h_count, r);
    let ghost banks = word(p.reg_p_count, h);
    put_tag(&mut out, b'P', Ghost(tag(1, banks)))?;
    put_tag(&mut out, 1, Ghost(banks))?;
    put_word(&mut out, p.reg_p_count, Ghost(h))?;
    put_word(&mut out, p.reg_h_count, Ghost(r))?;
    put_word(&mut out, p.reg_r_count, Ghost(rd))?;
    put_word(&mut out, p.reg_rd_count, Ghost(f))?;
    put_word(&mut out, p.reg_f_count, Ghost(body))?;
    put_body(&mut out, &p.body, MAX_STMT_DEPTH, Ghost(t))?;
    assert(program_bytes(*p) =~= out@);
    Ok(out)
}

/// Read a complete structural program. No register, target or launch
/// legality is inferred from an accepted frame.
pub fn read_program(bytes: &[u8]) -> (r: Result<KernelProgram, WireError>)
    ensures
        r is Ok ==> canonical_program(r->Ok_0, bytes@),
        forall|p: KernelProgram| #[trigger]
            canonical_program(p, bytes@) ==> r is Ok && same_program(p, r->Ok_0),
        forall|a: KernelProgram, b: KernelProgram|
            #![trigger canonical_program(a, bytes@), canonical_program(b, bytes@)]
            canonical_program(a, bytes@) && canonical_program(b, bytes@) ==> same_program(a, b),
{
    if bytes.len() > MAX_BYTES {
        return Err(WireError::Capacity);
    }
    let (object, s) = get_tag(bytes)?;
    let (version, s) = get_tag(s)?;
    if object != b'P' || version != 1 {
        return Err(WireError::InvalidTag);
    }
    let (reg_p_count, s) = get_word(s)?;
    let (reg_h_count, s) = get_word(s)?;
    let (reg_r_count, s) = get_word(s)?;
    let (reg_rd_count, s) = get_word(s)?;
    let (reg_f_count, s) = get_word(s)?;
    let (body, s) = get_body(s, MAX_STMT_DEPTH)?;
    if !s.is_empty() {
        return Err(WireError::TrailingBytes);
    }
    assert(s@ =~= seq![]);
    let p = KernelProgram {
        reg_p_count,
        reg_h_count,
        reg_r_count,
        reg_rd_count,
        reg_f_count,
        body,
    };
    assert forall|a: KernelProgram| #[trigger] canonical_program(a, bytes@) implies same_program(
        a,
        p,
    ) by {}
    assert forall|a: KernelProgram, b: KernelProgram|
        #![trigger canonical_program(a, bytes@), canonical_program(b, bytes@)]
        canonical_program(a, bytes@) && canonical_program(b, bytes@) implies same_program(a, b) by {
        same_decoded_body(a.body@, b.body@, p.body@);
    }
    Ok(p)
}

proof fn same_decoded_body(a: Seq<KernelStmt>, b: Seq<KernelStmt>, c: Seq<KernelStmt>)
    requires
        same_body(a, c),
        same_body(b, c),
    ensures
        same_body(a, b),
    decreases a,
{
    assert forall|i: int| 0 <= i < a.len() implies same_stmt(a[i], b[i]) by {
        assert(same_stmt(a[i], c[i]));
        assert(same_stmt(b[i], c[i]));
        match a[i] {
            KernelStmt::Inst { .. } => {},
            KernelStmt::If { then_body, else_body, .. } => {
                same_decoded_body(then_body@, b[i]->If_then_body@, c[i]->If_then_body@);
                same_decoded_body(else_body@, b[i]->If_else_body@, c[i]->If_else_body@);
            },
            KernelStmt::WhileLtU32 { body, .. } => same_decoded_body(
                body@,
                b[i]->WhileLtU32_body@,
                c[i]->WhileLtU32_body@,
            ),
        }
    }
}

proof fn same_body_encoding(a: Seq<KernelStmt>, b: Seq<KernelStmt>, depth: u32, t: Seq<u8>)
    requires
        same_body(a, b),
    ensures
        valid_body(a, depth) == valid_body(b, depth),
        statements(a, t) == statements(b, t),
        contents(a, t) == contents(b, t),
    decreases a,
{
    if a.len() > 0 {
        assert forall|i: int| 0 <= i < a.skip(1).len() implies same_stmt(
            a.skip(1)[i],
            b.skip(1)[i],
        ) by {
            assert(same_stmt(a[i + 1], b[i + 1]));
        }
        same_body_encoding(a.skip(1), b.skip(1), depth, t);
        let rest = contents(a.skip(1), t);
        assert(same_stmt(a[0], b[0]));
        let child = if depth > 0 {
            (depth - 1) as u32
        } else {
            0u32
        };
        match a[0] {
            KernelStmt::Inst { inst, .. } => {
                normalized_inst(inst, rest);
                normalized_inst(b[0]->Inst_inst, rest);
            },
            KernelStmt::If { then_body, else_body, .. } => {
                same_body_encoding(else_body@, b[0]->If_else_body@, child, rest);
                same_body_encoding(
                    then_body@,
                    b[0]->If_then_body@,
                    child,
                    statements(else_body@, rest),
                );
            },
            KernelStmt::WhileLtU32 { body, .. } => same_body_encoding(
                body@,
                b[0]->WhileLtU32_body@,
                child,
                rest,
            ),
        }
        assert(valid_stmt(a[0], depth) == valid_stmt(b[0], depth));
        assert(stmt(a[0], rest) == stmt(b[0], rest));
        valid_split(a, depth);
        valid_split(b, depth);
    }
}

proof fn valid_split(v: Seq<KernelStmt>, depth: u32)
    requires
        v.len() > 0,
    ensures
        valid_body(v, depth) == (v.len() <= MAX_BYTES && valid_stmt(v[0], depth) && valid_body(
            v.skip(1),
            depth,
        )),
{
    if valid_body(v, depth) {
        assert forall|i: int| 0 <= i < v.skip(1).len() implies valid_stmt(v.skip(1)[i], depth) by {
            assert(valid_stmt(v[i + 1], depth));
        }
    } else if valid_stmt(v[0], depth) && valid_body(v.skip(1), depth) {
        assert forall|i: int| 0 <= i < v.len() implies valid_stmt(v[i], depth) by {
            if i > 0 {
                assert(valid_stmt(v.skip(1)[i - 1], depth));
            }
        }
    }
}

/// Allocation differences preserve both admissibility and the entire frame.
pub proof fn same_program_encoding(a: KernelProgram, b: KernelProgram)
    requires
        same_program(a, b),
    ensures
        program_capacity(a) == program_capacity(b),
        program_bytes(a) == program_bytes(b),
{
    same_body_encoding(a.body@, b.body@, MAX_STMT_DEPTH, seq![]);
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use verikernel_model::launch::CmpOp;
    use KernelInst::*;

    fn r(id: u32) -> Reg32 {
        Reg32 { id }
    }
    fn f(id: u32) -> RegF32 {
        RegF32 { id }
    }
    fn rd(id: u32) -> Reg64 {
        Reg64 { id }
    }

    fn program(body: Vec<KernelStmt>) -> KernelProgram {
        KernelProgram {
            reg_p_count: 1,
            reg_h_count: 2,
            reg_r_count: 3,
            reg_rd_count: 4,
            reg_f_count: 5,
            body,
        }
    }

    fn at(inst: KernelInst) -> KernelStmt {
        KernelStmt::Inst {
            site_id: 0x12345678,
            inst,
        }
    }

    fn round_trip(p: &KernelProgram) -> Vec<u8> {
        let bytes = freeze_program(p).unwrap();
        let decoded = read_program(&bytes).unwrap();
        assert_eq!(&decoded, p);
        assert_eq!(freeze_program(&decoded).unwrap(), bytes);
        bytes
    }

    #[test]
    fn equal_words_do_not_erase_literal_provenance() {
        let bits = 0x3db5_04f3;
        let wire = |src_f32| {
            round_trip(&program(vec![at(MovF32 {
                dst_f: f(2),
                src_f32,
            })]))
        };
        let raw = wire(F32Operand::Bits { bits });
        let sqrt = wire(F32Operand::Rounded {
            value: Constant::InvSqrt { n: 128 },
            bits,
        });
        let log = wire(F32Operand::Rounded {
            value: Constant::InvLog { n: 128 },
            bits,
        });
        assert_ne!(raw, sqrt);
        assert_ne!(sqrt, log);
        assert_ne!(
            sqrt,
            wire(F32Operand::Rounded {
                value: Constant::InvSqrt { n: 129 },
                bits
            })
        );
        assert!(read_program(&sqrt[..sqrt.len() - 1]).is_err());
    }

    #[test]
    fn instruction_tags_and_typed_payloads() {
        let a = U32Operand::Imm { val: u32::MAX };
        let b = U32Operand::Reg { reg: r(3) };
        let bits = F32Operand::Bits { bits: 0xffc01234 };
        let reg = F32Operand::Reg { reg: f(12) };
        let pred = Pred { id: 42 };
        let tmp_h = Reg16 { id: 4 };
        let target = MbarTarget::AddrReg { addr: r(7) };
        let region = MbarTarget::StaticRegion {
            region_id: 0x80000000,
        };
        let a_r4 = [r(4), r(3), r(9), r(1)];
        let instructions = [
            LoadParamU32 {
                dst_r: r(7),
                param_id: 9,
            },
            LoadParamU64 {
                dst_rd: rd(2),
                param_id: 0,
            },
            LoadParamTensorMap {
                dst_rd: rd(1),
                param_id: u32::MAX,
            },
            ReadSpecial {
                dst_r: r(6),
                reg: SpecialReg::LaneId,
            },
            MovU32 {
                dst_r: r(2),
                src_u32: a,
            },
            MovF32 {
                dst_f: f(3),
                src_f32: bits,
            },
            SmemBase {
                dst_r: r(3),
                region_id: 9,
            },
            AddU32 {
                dst_r: r(1),
                lhs_r: r(2),
                rhs_u32: a,
            },
            SubU32 {
                dst_r: r(9),
                lhs_r: r(3),
                rhs_u32: b,
            },
            MulLoU32 {
                dst_r: r(2),
                lhs_r: r(1),
                rhs_u32: b,
            },
            MadLoU32 {
                dst_r: r(4),
                a_r: r(2),
                b_u32: b,
                c_r: r(1),
            },
            MinU32 {
                dst_r: r(2),
                lhs_r: r(1),
                rhs_r: r(3),
            },
            ShlB32 {
                dst_r: r(1),
                src_r: r(2),
                shift: 31,
            },
            ShrU32 {
                dst_r: r(2),
                src_r: r(1),
                shift: 32,
            },
            AndB32 {
                dst_r: r(1),
                src_r: r(2),
                mask: 0x80000000,
            },
            XorB32 {
                dst_r: r(1),
                lhs_r: r(2),
                rhs_u32: a,
            },
            SelpU32 {
                dst_r: r(3),
                a_u32: a,
                b_u32: b,
                pred,
            },
            CvtU64U32 {
                dst_rd: rd(3),
                src_r: r(9),
            },
            OrB64Imm {
                dst_rd: rd(9),
                src_rd: rd(3),
                imm64: 1 << 63,
            },
            AddU64 {
                dst_rd: rd(3),
                lhs_rd: rd(2),
                rhs_rd: rd(1),
            },
            AddU64Imm {
                dst_rd: rd(9),
                lhs_rd: rd(3),
                imm64: u64::MAX,
            },
            MulWideU32 {
                dst_rd: rd(3),
                lhs_r: r(7),
                rhs_u32: b,
            },
            SetpU32 {
                dst_p: pred,
                op: CmpOp::Ge,
                lhs_r: r(7),
                rhs_u32: a,
            },
            AddRnF32 {
                dst_f: f(1),
                lhs_f: f(2),
                rhs_f32: bits,
            },
            SubRnF32 {
                dst_f: f(1),
                lhs_f: f(2),
                rhs_f: f(3),
            },
            MulRnF32 {
                dst_f: f(1),
                lhs_f: f(2),
                rhs_f32: reg,
            },
            FmaRnF32 {
                dst_f: f(1),
                a_f: f(2),
                b_f: f(3),
                c_f: f(4),
            },
            MaxF32 {
                dst_f: f(2),
                lhs_f: f(3),
                rhs_f: f(4),
            },
            SelpF32 {
                dst_f: f(1),
                a_f32: bits,
                b_f: f(2),
                pred,
            },
            Ex2ApproxF32 {
                dst_f: f(1),
                src_f: f(2),
                ftz: true,
            },
            RcpApproxFtzF32 {
                dst_f: f(1),
                src_f: f(2),
            },
            CvtRnBf16x2F32 {
                dst_r: r(1),
                hi_f: f(2),
                lo_f: f(3),
            },
            ShflSyncBflyF32 {
                dst_f: f(4),
                src_f: f(2),
                offset: 1,
                clamp: 31,
                membermask: 0xabcdef01,
            },
            LdGlobalF32 {
                dst_f: f(7),
                addr_rd: rd(2),
            },
            StGlobalF32 {
                addr_rd: rd(7),
                val_f: f(2),
            },
            LdGlobalBf16ToF32 {
                dst_f: f(7),
                tmp_h,
                addr_rd: rd(2),
            },
            StGlobalF32AsBf16 {
                addr_rd: rd(7),
                tmp_h,
                val_f: f(2),
            },
            LdMatrixX4B16 {
                dst_r4: a_r4,
                addr_r: r(6),
                trans: true,
            },
            StMatrixX4B16 {
                addr_r: r(5),
                vals_r4: a_r4,
                trans: false,
            },
            TmaLoadG2S {
                map_id: 7,
                desc_rd: rd(3),
                dst_smem: r(4),
                coords: vec![r(2), r(1), r(2)].into(),
                mbar: region,
            },
            TmaStoreS2G {
                map_id: 8,
                desc_rd: rd(3),
                coords: vec![].into(),
                src_smem: r(7),
            },
            BulkCommitGroup,
            BulkWaitGroup {
                max_pending: 7,
                read_only: false,
            },
            FenceProxyAsyncSharedCta,
            BarSync,
            MbarrierInit {
                target,
                expected_arrivals: 17,
            },
            FenceMbarrierInitReleaseCluster,
            MbarrierArriveExpectTx {
                target: region,
                tx_bytes: 64,
            },
            MbarrierArrive { target },
            MbarrierWaitParity {
                target,
                parity: ParityOperand::Imm { val: 3 },
                pred,
            },
            SetMaxNReg {
                regs: 255,
                is_inc: true,
            },
            MmaSyncBf16M16N8K16 {
                d_f4: [f(3), f(5), f(1), f(0)],
                a_r4,
                b_r2: [r(2), r(1)],
                c_f4: [f(0), f(3), f(5), f(1)],
            },
            WgmmaFence,
            WgmmaMmaAsyncSsBf16 {
                d_regs: vec![f(5), f(3), f(5)].into(),
                desc_a: rd(4),
                desc_b: rd(3),
                n_dim: 13,
                scale_d: true,
                trans_a: false,
                trans_b: true,
            },
            WgmmaMmaAsyncRsBf16 {
                d_regs: vec![f(4), f(3)].into(),
                a_r4,
                desc_b: rd(8),
                n_dim: 97,
                scale_d: false,
                trans_b: true,
            },
            WgmmaCommitGroup,
            WgmmaWaitGroup { max_pending: 8 },
            RsqrtApproxFtzF32 {
                dst_f: f(1),
                src_f: f(2),
            },
            LdGlobalU32 {
                dst_r: r(3),
                addr_rd: rd(2),
            },
            StGlobalU32 {
                addr_rd: rd(7),
                val_r: r(2),
            },
            LdGlobalU64 {
                dst_rd: rd(4),
                addr_rd: rd(2),
            },
            LdAcquireSysGlobalU32 {
                dst_r: r(5),
                addr_rd: rd(3),
            },
            StReleaseSysGlobalU32 {
                addr_rd: rd(6),
                val_r: r(1),
            },
        ];
        for (tag, inst) in instructions.into_iter().enumerate() {
            let bytes = round_trip(&program(vec![at(inst)]));
            assert_eq!(usize::from(bytes[31]), tag);
        }
    }

    #[test]
    fn operand_tags_are_distinct_and_closed() {
        use SpecialReg::*;
        for (code, reg) in [
            TidX, TidY, TidZ, LaneId, CtaIdX, CtaIdY, CtaIdZ, NCtaIdX, NCtaIdY, NCtaIdZ,
        ]
        .into_iter()
        .enumerate()
        {
            let mut p = program(vec![at(ReadSpecial {
                dst_r: r(u32::MAX),
                reg,
            })]);
            p.reg_r_count = u32::MAX;
            let mut bytes = round_trip(&p);
            assert_eq!(usize::from(bytes[36]), code);
            bytes[36] = 10;
            assert_eq!(read_program(&bytes), Err(WireError::InvalidTag));
        }
        for (code, op) in [
            CmpOp::Eq,
            CmpOp::Ne,
            CmpOp::Lt,
            CmpOp::Le,
            CmpOp::Gt,
            CmpOp::Ge,
        ]
        .into_iter()
        .enumerate()
        {
            let mut bytes = round_trip(&program(vec![at(SetpU32 {
                dst_p: Pred { id: 3 },
                op,
                lhs_r: r(7),
                rhs_u32: U32Operand::Reg { reg: r(3) },
            })]));
            assert_eq!(usize::from(bytes[36]), code);
            bytes[36] = 6;
            assert_eq!(read_program(&bytes), Err(WireError::InvalidTag));
        }
        let wait = at(MbarrierWaitParity {
            target: MbarTarget::StaticRegion { region_id: 5 },
            parity: ParityOperand::Imm { val: 5 },
            pred: Pred { id: 5 },
        });
        let bytes = round_trip(&program(vec![wait]));
        for offset in [32, 37] {
            let mut bad = bytes.clone();
            bad[offset] = 2;
            assert_eq!(read_program(&bad), Err(WireError::InvalidTag));
        }
    }

    #[test]
    fn exact_v1_frame_and_unknown_tags() {
        let bytes = [
            b'P', 1, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0, 5, 0, 0, 0, 1, 0, 0, 0, 0,
            0x78, 0x56, 0x34, 0x12, 4, 7, 0, 0, 0, 1, 0, 0, 0, 128,
        ];
        let p = program(vec![at(MovU32 {
            dst_r: r(7),
            src_u32: U32Operand::Imm { val: 1 << 31 },
        })]);
        assert_eq!(round_trip(&p), bytes);
        for offset in [0, 1, 26, 31, 36] {
            let mut bad = bytes;
            bad[offset] = 255;
            assert_eq!(read_program(&bad), Err(WireError::InvalidTag));
        }
        let mut bad = bytes;
        bad[22..26].fill(255);
        assert_eq!(read_program(&bad), Err(WireError::Truncated));
        let mut bad = round_trip(&program(vec![at(BulkWaitGroup {
            max_pending: 0,
            read_only: true,
        })]));
        *bad.last_mut().unwrap() = 2;
        assert_eq!(read_program(&bad), Err(WireError::InvalidTag));
        let mut bad = round_trip(&program(vec![at(TmaStoreS2G {
            map_id: 0,
            desc_rd: rd(0),
            coords: vec![].into(),
            src_smem: r(0),
        })]));
        bad[40..44].copy_from_slice(&134217728u32.to_le_bytes());
        assert_eq!(read_program(&bad), Err(WireError::Truncated));
        bad[40..44].fill(255);
        assert_eq!(read_program(&bad), Err(WireError::Truncated));
    }

    #[test]
    fn nested_sites_branches_and_loop_annotations() {
        let p = program(vec![
            KernelStmt::WhileLtU32 {
                site_id: u32::MAX,
                iv: r(8),
                limit: r(3),
                step: 0,
                cond_pred: Pred { id: 7 },
                loop_state_u32: vec![r(8), r(2), r(8)],
                loop_state_f32: vec![f(5), f(2)],
                body: vec![KernelStmt::If {
                    site_id: u32::MAX,
                    cond: Pred { id: 3 },
                    then_body: vec![
                        at(MbarrierWaitParity {
                            target: MbarTarget::StaticRegion { region_id: 1 },
                            parity: ParityOperand::Reg { reg: r(3) },
                            pred: Pred { id: 5 },
                        }),
                        at(BarSync),
                    ],
                    else_body: vec![at(WgmmaFence)],
                }],
            },
            at(WgmmaCommitGroup),
        ]);
        let mut bytes = round_trip(&p);
        for n in 0..bytes.len() {
            assert_eq!(read_program(&bytes[..n]), Err(WireError::Truncated));
        }
        bytes.push(0);
        assert_eq!(read_program(&bytes), Err(WireError::TrailingBytes));
    }

    #[test]
    fn depth_counts_control_nodes_not_siblings_or_leaf_instructions() {
        let mut p = program((0..1000).map(|_| at(BarSync)).collect());
        for site_id in 0..MAX_STMT_DEPTH {
            p.body = vec![KernelStmt::If {
                site_id,
                cond: Pred { id: 17 },
                then_body: p.body,
                else_body: vec![],
            }];
        }
        let bytes = round_trip(&p);
        p.body = vec![KernelStmt::If {
            site_id: 0,
            cond: Pred { id: 17 },
            then_body: p.body,
            else_body: vec![],
        }];
        assert_eq!(freeze_program(&p), Err(WireError::Capacity));
        let mut deeper = bytes[..22].to_vec();
        deeper.extend_from_slice(&[1, 0, 0, 0, 1, 0, 0, 0, 0, 17, 0, 0, 0]);
        deeper.extend_from_slice(&bytes[22..]);
        deeper.extend_from_slice(&[0; 4]);
        assert_eq!(read_program(&deeper), Err(WireError::Capacity));
    }
}
