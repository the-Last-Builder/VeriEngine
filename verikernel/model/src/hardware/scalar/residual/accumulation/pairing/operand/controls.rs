//! All three cells below hold BF16 one. A single load can serve both
//! iterations of a constant read, not both iterations of an indexed read.
use super::*;
use verimath_model::analysis::exponential;
use verimath_model::opspec::UnaryOp;

verus! {

spec fn id(node: u32) -> ValueId {
    ValueId { node, output: 0 }
}

spec fn graph() -> Seq<Expr> {
    seq![
        Expr::Local { depth: 0 },
        Expr::Coord { axis: 0 },
        Expr::Read { buf: 0, index: id(1) },
        Expr::At { value: id(2), extent: 2, index: id(0) },
        Expr::IntLit { int_val: 0 },
        Expr::Read { buf: 0, index: id(4) },
        Expr::Read { buf: 1, index: id(4) },
        Expr::IntLit { int_val: 1 },
        Expr::Unary { unary_op: UnaryOp::ToReal, arg: id(7) },
        Expr::Local { depth: 1 },
        Expr::Binary { binary_op: BinaryOp::Mul, lhs: id(8), rhs: id(5) },
        Expr::Binary { binary_op: BinaryOp::Add, lhs: id(9), rhs: id(8) },
        Expr::Binary { binary_op: BinaryOp::Add, lhs: id(9), rhs: id(10) },
    ]
}

spec fn sums() -> weighted::Sums {
    weighted::Sums {
        mass: weighted::Sum { step: id(11), acc: id(9), term: id(8) },
        numerator: weighted::Sum { step: id(12), acc: id(9), term: id(10) },
        weight: id(8),
        value: id(5),
    }
}

spec fn ones(e: weighted::Environment) -> bool {
    &&& e.nodes == e.op.math.nodes@
    &&& e.nodes == graph()
    &&& e.op.domain.buffers@.len() >= 2
    &&& expr::buffer_dtype_at(&e.op, 0) == Storage::Bf16
    &&& expr::buffer_dtype_at(&e.op, 1) == Storage::Bf16
    &&& expr::readable_buffer(&e.op, 0) && expr::readable_buffer(&e.op, 1)
    &&& buffer_shape(&e.op, &e.input, 0) == seq![2int]
    &&& buffer_shape(&e.op, &e.input, 1) == seq![1int]
    &&& old_bits(&e.input, 0, seq![0int]) == 0x3f80
    &&& old_bits(&e.input, 0, seq![1int]) == 0x3f80
    &&& old_bits(&e.input, 1, seq![0int]) == 0x3f80
}

spec fn cell() -> Cell {
    Cell { buf: 0, index: 0 }
}

spec fn program() -> Seq<FlatPtxLine> {
    let rd = Reg64 { id: 0 };
    let f = RegF32 { id: 0 };
    let h = Reg16 { id: 0 };
    seq![
        FlatPtxLine::Inst { inst: KernelInst::LoadParamU64 { dst_rd: rd, param_id: 0 } },
        FlatPtxLine::Inst {
            inst: KernelInst::LdGlobalBf16ToF32 { dst_f: f, tmp_h: h, addr_rd: rd },
        },
        FlatPtxLine::Ret,
    ]
}

proof fn parameter_load(r: Run, a: int)
    requires
        r.lines == program(),
        r.init == spec_initial_state_for_counts(0, 1, 0, 1, 1, r.init.mem),
        r.ctx.params_u64.dom().contains(0),
        r.ctx.params_u64[0u32] == a,
        a % 2 == 0 && a + 2 <= 18446744073709551616,
        spec_bytes_initialized(r.init.mem, a, 2),
        spec_load_u16_le(r.init.mem, a) == 0x3f80,
    ensures
        r.before(1).pc == 1,
        r.before(1).mem == r.init.mem,
        spec_current_f(spec_next_state(r.lines, r.ctx, r.before(1)), RegF32 { id: 0 }) == Ok(
            0x3f800000int,
        ),
        r.event(1) matches Some(ev) && ev.addr == a && ev.width == 2,
{
    let ctx = r.ctx;
    let lines = r.lines;
    let mem = r.init.mem;
    let rd = Reg64 { id: 0 };
    let f = RegF32 { id: 0 };
    let h = Reg16 { id: 0 };
    let s = r.before(1);
    reveal_with_fuel(spec_trace_state_after, 2);
    assert(s.pc == 1 && s.mem == mem && spec_current_rd(s, rd) == Ok(a));
    assert(bf16::spec_address(s, h, rd) == Ok(a));
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::Bf16.finite(0x3f80)) by (compute);
    lemma_widen(ctx.target_arch, 0x3f80);
    lemma_first_uninit_byte_none_iff_initialized(mem, a, 2);
    bf16::lemma_load(ctx, s, f, h, rd, 0);
    bf16::lemma_load(ctx, s, f, h, rd, 1);
    assert(bf16::spec_load(ctx, s, f, h, rd, 0) is Ok);
    assert(spec_is_next(lines, ctx, s));
    assert(spec_current_f(spec_next_state(lines, ctx, s), f) == Ok(0x3f800000int));
}

proof fn load(e: weighted::Environment, params: Seq<CoreParamDecl>, ctx: ThreadContext) -> (r: Run)
    requires
        ones(e),
        ownership::layout(&e.op, &e.input, params, ctx),
    ensures
        r.bound(e),
        r.ctx == ctx,
        r.fetched(e, 1, 0x3f800000, cell()),
{
    hide(input_valid);
    hide(buffer_shape);
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(spec_trace_state_after);
    let mem = ownership::lemma_realize(&e.op, &e.input, params, ctx);
    let a = ctx.params_u64[0u32] as int;
    let p = seq![0int];
    assert(effects::f32_cell(&e.op, &e.input, 0, p));
    ownership::lemma_cell_bounds(&e.op, &e.input, params, ctx, mem, 0, p);
    assert(element::at(&e.op, ctx, 0, p) == a);
    assert(element::load(Storage::Bf16, mem, a) == 0x3f80);
    assert(spec_bytes_initialized(mem, a, 2));
    let init = spec_initial_state_for_counts(0, 1, 0, 1, 1, mem);
    let r = Run { params, lines: program(), ctx, init };
    parameter_load(r, a);
    r
}

proof fn leaves(e: weighted::Environment, i: int, acc: Value)
    requires
        e.nodes == graph(),
        0 <= i < 2,
    ensures
        ({
            let f = frame(e, i, acc);
            &&& source(e, f, id(3)) == Some(Cell { buf: 0, index: i })
            &&& source(e, f, id(5)) == Some(cell())
            &&& source(e, f, id(6)) == Some(Cell { buf: 1, index: 0 })
            &&& e.at(f, id(8)) == Value::Real(exact(1real))
        }),
{
    hide(Quantity::value);
    hide(Cut::native);
    let f = frame(e, i, acc);
    let producer = weighted::Environment { coords: seq![i], ..e };
    assert(f[0] == Value::Int(i));
    assert(e.at(f, id(0)) == Value::Int(i));
    assert(producer.at(f, id(1)) == Value::Int(i));
    assert(e.at(f, id(4)) == Value::Int(0));
    assert(e.at(f, id(7)) == Value::Int(1));
}

proof fn indexed(r: Run, e: weighted::Environment)
    requires
        ones(e),
        r.bound(e),
        r.fetched(e, 1, 0x3f800000, cell()),
{
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(input_valid);
    hide(buffer_shape);
    hide(expr::eval_node);
    hide(Cut::native);
    let word = 0x3f800000int;
    let zero = Value::Real(exact(0real));
    let first = frame(e, 0, zero);
    let next = frame(e, 1, zero);
    let neighbor = Cell { buf: 0, index: 1 };
    let foreign = Cell { buf: 1, index: 0 };
    leaves(e, 0, zero);
    leaves(e, 1, zero);
    lemma_operand(r, e, id(3), first, 1, word);
    lemma_read(e, next, id(3), neighbor);
    lemma_read(e, next, id(6), foreign);
    lemma_widen_value(0x3f80);
    assert(e.at(first, id(3)) == e.at(next, id(3)));
    assert(e.at(first, id(3)) == e.at(next, id(6)));
    let ev = r.event(1)->Some_0;
    lemma_wrong_cell(r, e, id(3), next, 1, word, neighbor, cell(), ev);
    lemma_wrong_cell(r, e, id(6), next, 1, word, foreign, cell(), ev);
    assert(!r.supplies(e, id(3), next, 1, word));
    assert(!r.supplies(e, id(6), next, 1, word));
}

spec fn rows() -> Seq<Step> {
    let s = Step {
        weight: 0x3f800000,
        half: Some(0x3f80),
        wide: 0x3f800000,
        value: 0x3f800000,
        out: Pair { mass: 0x3f800000, numerator: 0x3f800000 },
    };
    seq![s, Step { out: Pair { mass: 0x40000000, numerator: 0x40000000 }, ..s }]
}

proof fn operations()
    ensures
        admissible(TargetArch::Sm90a, rows()),
        Storage::F32.decode(0x3f800000) == 1real,
{
    reveal(vstd::arithmetic::power::pow);
    reveal(dy_int_to_rat);
    reveal(dy_to_rat);
    reveal(rat_mul);
    reveal(rat_add);
    reveal(rat_sub);
    reveal(rat_abs);
    reveal(rat_le);
    reveal(rat_lt);
    assert({
        let t = Storage::F32;
        let b = Storage::Bf16;
        let h = spec_hw_profile(TargetArch::Sm90a);
        let u = binary_value(t, 0x3f800000);
        let two = binary_value(t, 0x40000000);
        let a = rat_add(binary_value(t, 0), u);
        let p = rounding::fma_exact(0x3f800000, 0x3f800000, 0);
        let d = rat_add(u, u);
        let q = rounding::fma_exact(0x3f800000, 0x3f800000, 0x3f800000);
        &&& t.sign_bit() == 0x80000000 && t.finite(0) && t.finite(0x3f800000) && t.finite(
            0x40000000,
        )
        &&& t.decode(0x3f800000) == 1real && b.finite(0x3f80)
        &&& spec_hw_f32_finite(h, u) && b.castable(rat_real(u)) && rn_cell(b, 0x3f80, u, false)
        &&& spec_hw_bf16_cast_axiom(h, u, binary_value(b, 0x3f80))
        &&& t.castable(rat_real(a)) && t.castable(rat_real(p))
        &&& t.castable(rat_real(d)) && t.castable(rat_real(q))
        &&& rn_cell(t, 0x3f800000, a, false) && rn_cell(t, 0x3f800000, p, false)
        &&& rn_cell(t, 0x40000000, d, false) && rn_cell(t, 0x40000000, q, false)
        &&& spec_hw_f32_round_axiom(u, a, h.f32_add_rel, h.f32_subnormal_abs)
        &&& spec_hw_f32_round_axiom(u, p, h.f32_fma_rel, h.f32_subnormal_abs)
        &&& spec_hw_f32_round_axiom(two, d, h.f32_add_rel, h.f32_subnormal_abs)
        &&& spec_hw_f32_round_axiom(two, q, h.f32_fma_rel, h.f32_subnormal_abs)
    }) by (compute);
    vstd::set_lib::lemma_int_range(0, 65536);
    vstd::set_lib::lemma_int_range(0, 0x100000000);
    broadcast use ScalarResult::lemma_from_codes;

    assert(rows()[0].allowed(TargetArch::Sm90a, at(rows(), 0)));
    assert(rows()[1].allowed(TargetArch::Sm90a, at(rows(), 1)));
    assert forall|i: int| 0 <= i < rows().len() implies #[trigger] rows()[i].allowed(
        TargetArch::Sm90a,
        at(rows(), i),
    ) by {
        assert(i == 0 || i == 1);
    }
}

proof fn reuse(e: weighted::Environment, params: Seq<CoreParamDecl>, ctx: ThreadContext)
    requires
        ones(e),
        ownership::layout(&e.op, &e.input, params, ctx),
        ctx.target_arch == TargetArch::Sm90a,
{
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(input_valid);
    hide(Step::allowed);
    hide(expr::eval_node);
    hide(Cut::native);
    hide(buffer_shape);
    hide(Cut::wf);
    hide(Cut::point);
    hide(Cut::le);
    let r = load(e, params, ctx);
    indexed(r, e);
    operations();
    let z = Cut::point(0real);
    let u = Cut::point(1real);
    let xs = Samples { scores: seq![z, z], values: seq![u, u], active: seq![true, true] };
    let loads = seq![1nat, 1nat];
    let steps = rows();
    let sums = sums();
    lemma_point(0real);
    lemma_point(1real);
    lemma_sub(z, z);
    lemma_add_zero(z.sub(z));
    exponential::lemma_exp_zero();
    lemma_abs_point(1real);
    assert forall|i: int, acc: Value|
        0 <= i < steps.len() && value_valid(acc) implies #[trigger] r.supplies(
        e,
        sums.value,
        frame(e, i, acc),
        loads[i],
        steps[i].value,
    ) by {
        assert(i == 0 || i == 1);
        leaves(e, i, acc);
    }
    assert forall|key: int| 0 <= key < 2 implies weighted::denotes(
        #[trigger] e.at(frame(e, key, Value::Real(exact(0real))), sums.value),
        xs.values[key],
    ) by {
        let f = frame(e, key, Value::Real(exact(0real)));
        assert(key == 0 || key == 1);
        lemma_operand(r, e, sums.value, f, loads[key], steps[key].value);
    }
    assert forall|key: int, acc: Value| 0 <= key < 2 && value_valid(acc) implies {
        let w = Quantity::exact(xs.term(key, z).mass);
        &&& Quantity::read(#[trigger] e.at(frame(e, key, acc), sums.mass.term)) == Some(w)
        &&& Quantity::read(#[trigger] e.at(frame(e, key, acc), sums.weight)) == Some(w)
    } by {
        assert(key == 0 || key == 1);
        leaves(e, key, acc);
    }
    assert(xs.wf()) by {
        assert forall|i: int| 0 <= i < 2 implies #[trigger] xs.active[i] && xs.scores[i] == z
            && xs.values[i] == u by {
            assert(i == 0 || i == 1);
        }
    }
    lemma_ordered(r, loads, steps, e, sums, xs, 0, 2);
    assert(ordered(ctx.target_arch, steps, xs, 0, 2) && sums.paired(e, xs, 0, 2));
}

} // verus!
