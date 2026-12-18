//! Controls start at uninitialized registers and use ordinary scalar rounds
//! to reach both the address and the data operands of the store.
use super::*;
use crate::ideal::*;
use crate::launch::TargetArch;

verus! {

spec fn contexts() -> Seq<ThreadContext> {
    Seq::new(
        32,
        |l: int|
            ThreadContext {
                target_arch: TargetArch::Sm90a,
                scalar_choices: |_: nat| 0int,
                coords: ThreadCoords {
                    tid_x: (32 + l) as u32,
                    tid_y: 0,
                    tid_z: 0,
                    lane_id: l as u32,
                    cta_x: 0,
                    cta_y: 0,
                    cta_z: 0,
                    ncta_x: 1,
                    ncta_y: 1,
                    ncta_z: 1,
                },
                params_u32: Map::empty(),
                params_u64: Map::empty(),
            },
    )
}

spec fn reg(id: u32) -> Reg32 {
    Reg32 { id }
}

spec fn src() -> [Reg32; 4] {
    [reg(2), reg(1), reg(0), reg(2)]
}

spec fn dst() -> [Reg32; 4] {
    [reg(0), reg(3), reg(2), reg(1)]
}

spec fn range() -> SharedRange {
    SharedRange { base: 512, bytes: 512 }
}

spec fn lines(st: bool, ld: bool) -> Seq<FlatPtxLine> {
    seq![
        FlatPtxLine::Inst {
            inst: KernelInst::ReadSpecial { dst_r: reg(1), reg: SpecialReg::TidX },
        },
        FlatPtxLine::Inst {
            inst: KernelInst::MulLoU32 {
                dst_r: reg(0),
                lhs_r: reg(1),
                rhs_u32: U32Operand::Imm { val: 16 },
            },
        },
        FlatPtxLine::Inst {
            inst: KernelInst::MulLoU32 {
                dst_r: reg(2),
                lhs_r: reg(1),
                rhs_u32: U32Operand::Imm { val: 65538 },
            },
        },
        FlatPtxLine::Inst {
            inst: KernelInst::StMatrixX4B16 { addr_r: reg(0), vals_r4: src(), trans: st },
        },
        FlatPtxLine::Inst {
            inst: KernelInst::LdMatrixX4B16 { addr_r: reg(0), dst_r4: dst(), trans: ld },
        },
        FlatPtxLine::Ret,
    ]
}

spec fn init() -> ThreadState {
    spec_initial_state_for_counts(0, 0, 4, 0, 0, Map::empty())
}

spec fn lane(n: nat, x: int) -> ThreadState {
    if n == 0 {
        init()
    } else {
        let s = spec_with_pc(spec_set_r(init(), 1, x), n);
        let s = if n >= 2 {
            spec_set_r(s, 0, x * 16)
        } else {
            s
        };
        if n >= 3 {
            spec_set_r(s, 2, x * 65538)
        } else {
            s
        }
    }
}

spec fn operands(n: nat) -> WarpState {
    WarpState { threads: Seq::new(32, |l: int| lane(n, 32 + l)), ..start(init()) }
}

// Resolve the concrete opcodes before quantifying over both warp sequences.
// Register updates, ideal transfer and the empty event belong to the same step.
proof fn scalar_lane(st: bool, ld: bool, n: nat, ctx: ThreadContext)
    requires
        n < 3,
        32 <= ctx.coords.tid_x < 64,
    ensures
        ({
            let code = lines(st, ld);
            let x = ctx.coords.tid_x as int;
            let s = lane(n, x);
            &&& spec_step(code, ctx, s) == StepOutcome::Next(lane(n + 1, x))
            &&& ideal_step(code, ctx, s, empty_ideal()) == Some(empty_ideal())
            &&& spec_step_mem_event(code, ctx, s, n) is None
        }),
{
    let code = lines(st, ld);
    let x = ctx.coords.tid_x as int;
    let s = lane(n, x);
    assert(s.pc == n);
    if n == 0 {
        assert(spec_step(code, ctx, s) == StepOutcome::Next(lane(1, x)));
    } else if n == 1 {
        assert(spec_step(code, ctx, s) == StepOutcome::Next(lane(2, x)));
    } else {
        assert(spec_step(code, ctx, s) == StepOutcome::Next(lane(3, x)));
    }
}

proof fn scalar_round(st: bool, ld: bool, n: nat)
    requires
        n < 3,
    ensures
        ordinary(
            lines(st, ld),
            contexts(),
            n,
            if n == 0 {
                start(init())
            } else {
                operands(n)
            },
            operands(n + 1),
        ),
{
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(lines);
    hide(lane);
    let code = lines(st, ld);
    let c = contexts();
    let pre = if n == 0 {
        start(init())
    } else {
        operands(n)
    };
    let post = operands(n + 1);
    assert(participants(c));
    assert forall|l: int| 0 <= l < 32 implies {
        let s = #[trigger] pre.threads[l];
        &&& spec_step(code, c[l], s) == StepOutcome::Next(post.threads[l])
        &&& ideal_step(code, c[l], s, pre.ideals[l]) == Some(post.ideals[l])
        &&& spec_step_mem_event(code, c[l], s, n) is None
        &&& pre.traces[l] == post.traces[l]
    } by {
        assert(32 <= c[l].coords.tid_x < 64);
        if n == 0 {
            reveal(lane);
            assert(lane(0, 32 + l) == init());
        }
        assert(pre.threads[l] == lane(n, 32 + l));
        scalar_lane(st, ld, n, c[l]);
    }
}

proof fn scalar_prefix(st: bool, ld: bool)
    ensures
        prefix(lines(st, ld), contexts(), init(), 3, operands(3)),
{
    hide(prefix);
    hide(ordinary);
    hide(collective);
    let code = lines(st, ld);
    let c = contexts();
    assert(participants(c));
    lemma_zero(code, c, init());
    scalar_round(st, ld, 0);
    lemma_next(code, c, init(), 0, start(init()), operands(1));
    scalar_round(st, ld, 1);
    lemma_next(code, c, init(), 1, operands(1), operands(2));
    scalar_round(st, ld, 2);
    lemma_next(code, c, init(), 2, operands(2), operands(3));
}

proof fn ready(st: bool, ld: bool)
    ensures
        warp_ready(lines(st, ld), operands(3).threads),
{
    let pre = operands(3);
    assert forall|l: int| 0 <= l < 32 implies spec_state_well_formed(#[trigger] pre.threads[l]) by {
        assert(spec_opt_seq_bounded(pre.threads[l].r, 4294967296));
    }
}

proof fn reached(st: bool, ld: bool)
    ensures
        prefix(lines(st, ld), contexts(), init(), 3, operands(3)),
        matrix_step(lines(st, ld), contexts(), range(), operands(3), Map::empty()) is Some,
{
    hide(warp_ready);
    hide(prefix);
    scalar_prefix(st, ld);
    ready(st, ld);
    let pre = operands(3);
    assert(participants(contexts()));
    assert(valid_rows(range(), pre, reg(0)));
    assert(disjoint_rows(rows(pre, reg(0))));
    assert forall|l: int, i: int| 0 <= l < 32 && 0 <= i < 4 implies #[trigger] spec_current_r(
        pre.threads[l],
        src()[i],
    ) is Ok by {
        assert(i == 0 || i == 1 || i == 2 || i == 3);
    }
}

proof fn both_orientations(trans: bool) {
    hide(matrix_step);
    hide(prefix);
    let code = lines(trans, trans);
    let pre = operands(3);
    reached(trans, trans);
    let mid = matrix_step(code, contexts(), range(), pre, Map::empty())->Some_0;
    assert(destinations(pre, dst()));
    let out = lemma_round_trip(
        code,
        contexts(),
        range(),
        pre,
        Map::empty(),
        mid,
        reg(0),
        src(),
        dst(),
        trans,
    );
    assert(spec_current_r(out.warp.threads[6], dst()[3]) == Ok(38int * 65538));
    assert(spec_current_r(out.warp.threads[6], dst()[0]) == Ok(38int * 65538));
}

// Non-transposed store followed by transposed load. Operand 3 of lane 6
// gets column 1 of rows 4 and 5, i.e. high halves from lanes 16 and 20.
proof fn transpose() {
    hide(prefix);
    hide(spec_state_well_formed);
    let code = lines(false, true);
    let pre = operands(3);
    let c = contexts();
    reached(false, true);
    let mid = matrix_step(code, c, range(), pre, Map::empty())->Some_0;
    lemma_store_frame(code, c, range(), pre, Map::empty(), mid, reg(0), src(), false);
    lemma_store_half(code, c, range(), pre, Map::empty(), mid, reg(0), src(), false, 16, 3, 1);
    lemma_store_half(code, c, range(), pre, Map::empty(), mid, reg(0), src(), false, 20, 3, 1);
    assert(mid.shared.get(962) == Some(48u16));
    assert(mid.shared.get(978) == Some(52u16));
    assert(warp_ready(code, mid.warp.threads));
    assert(destinations(mid.warp, dst()));
    assert(mid.writes.subset_of(mid.shared.dom()));
    let next = matrix_step(code, c, range(), mid.warp, mid.shared);
    assert(next is Some);
    let out = next->Some_0;
    lemma_load_word(code, c, range(), mid.warp, mid.shared, out, reg(0), dst(), true, 6, 3);
    assert(spec_current_r(out.warp.threads[6], reg(1)) == Ok(48int + 65536 * 52));
}

spec fn uniform(pc: nat, addr: int) -> WarpState {
    start(ThreadState { pc, r: seq![Some(addr), Some(0int), Some(0int), None], ..init() })
}

spec fn row() -> Map<int, u16> {
    Map::new(set_int_range(512, 528).filter(|a: int| a % 2 == 0), |a: int| (a / 2) as u16)
}

proof fn broadcast_not_race() {
    let pre = uniform(4, 512);
    let code = lines(false, false);
    let c = contexts();
    assert(participants(c));
    assert(warp_ready(code, pre.threads));
    assert(valid_rows(range(), pre, reg(0)));
    let r = rows(pre, reg(0));
    lemma_int_range(512, 528);
    assert forall|a: int| #[trigger] footprint(r).contains(a) implies row().dom().contains(a) by {
        let p = choose|p: int| in_row(r, p, a);
        assert(r[p] == 512);
    }
    assert(footprint(r).subset_of(row().dom()));
    let next = matrix_step(code, c, range(), pre, row());
    assert(next is Some);
    let out = next->Some_0;
    lemma_load_word(code, c, range(), pre, row(), out, reg(0), dst(), false, 1, 3);
    assert(spec_current_r(out.warp.threads[1], reg(1)) == Ok(258int + 65536 * 259));
    lemma_matrix_coord(range(), pre, reg(0), false, 3, 0, 1);
    assert(footprint(r).contains(526));
    assert(matrix_step(code, c, range(), pre, row().remove(526)) is None);

    let store = uniform(3, 512);
    assert(warp_ready(code, store.threads));
    assert(sources(store, src()) && valid_rows(range(), store, reg(0)));
    let w = rows(store, reg(0));
    assert(w[0] == w[31]);
    assert(!disjoint_rows(w));
    assert(matrix_step(code, c, range(), store, row()) is None);
}

proof fn invalid() {
    hide(prefix);
    hide(spec_state_well_formed);
    let pre = operands(3);
    let c = contexts();
    let code = lines(false, false);
    reached(false, false);
    let s = pre.threads[31];
    let extra = SharedRange { base: 512, bytes: 514 };
    let misaligned = WarpState { threads: pre.threads.update(31, spec_set_r(s, 0, 1010)), ..pre };
    assert(rows(misaligned, reg(0))[31] == 1010);
    assert(disjoint_rows(rows(misaligned, reg(0))));
    assert(matrix_step(code, c, extra, misaligned, Map::empty()) is None);
    let short = SharedRange { base: 512, bytes: 511 };
    assert(rows(pre, reg(0))[31] == 1008);
    assert(matrix_step(code, c, short, pre, Map::empty()) is None);
    let wraps = SharedRange { base: 512, bytes: 4294967296 };
    assert(matrix_step(code, c, wraps, pre, Map::empty()) is None);
    let missing = ThreadState { r: s.r.update(2, None), ..s };
    let uninit = WarpState { threads: pre.threads.update(31, missing), ..pre };
    assert(spec_current_r(uninit.threads[31], src()[3]) is Err);
    assert(matrix_step(code, c, range(), uninit, Map::empty()) is None);
    let bad = code.update(
        4,
        FlatPtxLine::Inst {
            inst: KernelInst::LdMatrixX4B16 { addr_r: reg(0), dst_r4: src(), trans: false },
        },
    );
    assert(matrix_step(bad, c, range(), uniform(4, 512), row()) is None);
    let no_addr = start(spec_with_pc(init(), 4));
    assert(spec_current_r(no_addr.threads[0], reg(0)) is Err);
    assert(!valid_rows(range(), no_addr, reg(0))) by {
        let a = rows(no_addr, reg(0))[0];
        assert(spec_current_r(no_addr.threads[0], reg(0)) != Ok(a));
    }
    assert(matrix_step(code, c, range(), no_addr, row()) is None);
    assert(matrix_step(code, c.take(31), range(), pre, Map::empty()) is None);
    let skew = WarpState { threads: pre.threads.update(31, spec_with_pc(s, 4)), ..pre };
    assert(skew.threads[31].pc != skew.threads[0].pc);
    assert(matrix_step(code, c, range(), skew, Map::empty()) is None);
}

} // verus!
