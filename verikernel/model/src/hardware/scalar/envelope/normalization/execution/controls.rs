//! One weight of three and a value of 3/2. Reuse the mass register
//! twice, so the selected reciprocal is visible only in the middle state.
use super::*;

verus! {

spec fn row() -> accumulation::Step {
    accumulation::Step {
        weight: 0x40400000,
        value: 0x3fc00000,
        half: Some(0x4040),
        wide: 0x40400000,
        out: accumulation::Pair { numerator: 0x40900000, mass: 0x40400000 },
    }
}

proof fn words()
    ensures
        ({
            let arch = TargetArch::Sm120;
            let p = row().out;
            &&& row().allowed(arch, accumulation::Pair { numerator: 0, mass: 0 })
            &&& Storage::F32.decode(p.numerator) == 9real / 2real
            &&& Storage::F32.decode(p.mass) == 3real
            &&& in_range(arch, p)
            &&& radius(arch, p.numerator, p.mass) < 3real / 1000000real
            &&& rcp_approx_ftz_f32(arch, p.mass).allows(0x3eaaaaab)
            &&& mul_rn_f32(arch, p.numerator, 0x3eaaaaab).allows(0x3fc00000)
        }),
{
    sfu_enclosures();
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
        let arch = TargetArch::Sm120;
        let h = spec_hw_profile(arch);
        let d = binary_value(t, 0x40400000);
        let n = binary_value(t, 0x40900000);
        let add = rat_add(binary_value(t, 0), d);
        let fma = rounding::fma_exact(0x40400000, 0x3fc00000, 0);
        let mul = rat_mul(n, binary_value(t, 0x3eaaaaab));
        &&& t.sign_bit() == 0x80000000 && t.finite(0) && t.finite(0x40400000)
        &&& t.finite(0x40900000) && t.finite(0x3fc00000) && t.finite(0x3eaaaaab)
        &&& t.decode(0x40400000) == 3real && t.decode(0x40900000) == 9real / 2real
        &&& b.finite(0x4040) && b.castable(rat_real(d)) && rn_cell(b, 0x4040, d, false)
        &&& spec_hw_bf16_cast_axiom(h, d, binary_value(b, 0x4040))
        &&& spec_hw_f32_finite(h, d)
        &&& t.castable(rat_real(add)) && rn_cell(t, 0x40400000, add, false)
        &&& t.castable(rat_real(fma)) && rn_cell(t, 0x40900000, fma, false)
        &&& t.castable(rat_real(mul)) && rn_cell(t, 0x3fc00000, mul, false)
        &&& spec_hw_f32_round_axiom(d, add, h.f32_add_rel, h.f32_subnormal_abs)
        &&& spec_hw_f32_round_axiom(n, fma, h.f32_fma_rel, h.f32_subnormal_abs)
        &&& spec_hw_f32_round_axiom(
            binary_value(t, 0x3fc00000),
            mul,
            h.f32_mul_rel,
            h.f32_subnormal_abs,
        )
        &&& in_range(arch, row().out)
        &&& radius(arch, 0x40900000, 0x40400000) < 3real / 1000000real
    }) by (compute);
    vstd::set_lib::lemma_int_range(0, 65536);
    vstd::set_lib::lemma_int_range(0, 0x100000000);
    broadcast use ScalarResult::lemma_from_codes;

}

proof fn fetched(base: ThreadContext) {
    hide(spec_step);
    hide(rcp_approx_ftz_f32);
    hide(mul_rn_f32);
    let ctx = ThreadContext {
        target_arch: TargetArch::Sm120,
        scalar_choices: |k: nat|
            if k == 7 {
                0x3eaaaaabint
            } else {
                0x3fc00000int
            },
        ..base
    };
    let n = RegF32 { id: 0 };
    let d = RegF32 { id: 1 };
    let regs = Registers { numerator: n, mass: d, reciprocal: d, quotient: d };
    let lines = seq![
        FlatPtxLine::Inst { inst: KernelInst::RcpApproxFtzF32 { dst_f: d, src_f: d } },
        FlatPtxLine::Inst {
            inst: KernelInst::MulRnF32 { dst_f: d, lhs_f: n, rhs_f32: F32Operand::Reg { reg: d } },
        },
    ];
    let s = ThreadState {
        scalar_ordinal: 7,
        f: seq![Some(0x40900000int), Some(0x40400000int)],
        ..spec_initial_state_for_counts(0, 0, 0, 0, 2, Map::empty())
    };
    let steps = seq![row()];
    words();
    assert forall|i: int| 0 <= i < steps.len() implies #[trigger] steps[i].allowed(
        ctx.target_arch,
        accumulation::at(steps, i),
    ) by {
        assert(i == 0);
    }
    let y = Cut::point(3real / 2real);
    let tol = Cut::point(1real / 1000000real);
    analysis::lemma_point(3real / 2real);
    analysis::lemma_point(1real / 1000000real);
    accumulation::lemma_prefix(ctx.target_arch, steps, 1, y);
    ring::lemma_mul_points(3real / 2real, 3real);
    addition::lemma_add_points(9real / 2real, -9real / 2real);
    assert(accumulation::signed(steps, 1, y) == Cut::point(0real));
    ring::quotient::lemma_abs_point(0real);
    let c = radius(ctx.target_arch, row().out.numerator, row().out.mass);
    addition::lemma_add_points(0real, c);
    ring::lemma_mul_points(1real / 1000000real, 3real);
    limits::lemma_point_order(c, 3real / 1000000real);
    lemma_charged(lines, ctx, s, regs, steps, 1, y, tol);
    let mid = spec_next_state(lines, ctx, s);
    let out = spec_next_state(lines, ctx, mid);
    op::lemma_resolve_scalar(rcp_approx_ftz_f32(ctx.target_arch, row().out.mass), 0x3eaaaaab);
    op::lemma_resolve_scalar(
        mul_rn_f32(ctx.target_arch, row().out.numerator, 0x3eaaaaab),
        0x3fc00000,
    );
    assert(mid.scalar_ordinal == 8 && mid.f[1] == Some(0x3eaaaaabint));
    assert(out.scalar_ordinal == 9 && out.f[1] == Some(0x3fc00000int));
    assert(accumulation::within_budget(steps, 1, y, 0x3fc00000, tol));

    // Both fetches agree with these bindings, but the first destroys N.
    let bad = Registers { reciprocal: n, ..regs };
    let alias = seq![FlatPtxLine::Inst { inst: bad.rcp() }, FlatPtxLine::Inst { inst: bad.mul() }];
    assert(!bad.ready(alias, s, row().out));
    assert(!regs.ready(lines.update(1, FlatPtxLine::Inst { inst: bad.mul() }), s, row().out));
}

} // verus!
