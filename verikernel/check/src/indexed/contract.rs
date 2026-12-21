//! Physical binding is constructive for every valid input. A separate input
//! witness establishes that the mathematical domain itself is inhabited.
use super::*;
use verimath_check::verigraph::check_spec_well_formed;

verus! {

pub open spec fn valid(s: &OpSpec) -> bool {
    let d = s.domain.dims@[0];
    let a = s.domain.scalars@[0];
    &&& well_formed(s)
    &&& single_output(s)
    &&& s.domain.buffers@.len() <= 16
    &&& s.domain.dims@.len() == 1
    &&& 1 <= d.min <= d.max <= 32768
    &&& d.multiple_of == 1
    &&& s.domain.scalars@.len() == 1
    &&& a.dtype is U32 && a.binds_dim == Some(0u32) && a.value_range is None
    &&& s.domain.constraints@.len() == 0
    &&& forall|i: int|
        0 <= i < s.domain.buffers@.len() ==> domain::admissible(
            &#[trigger] s.domain.buffers@[i],
            d.max,
        )
}

pub fn check(s: &OpSpec) -> (ok: bool)
    ensures
        ok ==> valid(s),
{
    if s.domain.dims.len() != 1 || s.domain.scalars.len() != 1 || !s.domain.constraints.is_empty()
        || s.math.outputs.len() != 1 {
        return false;
    }
    let d = s.domain.dims[0];
    let a = s.domain.scalars[0];
    let b = s.math.outputs[0].target as usize;
    let n = s.domain.buffers.len();
    if d.min == 0 || d.min > d.max || d.max > 32768 || d.multiple_of != 1
        || !matches!(a.dtype,Storage::U32) || !matches!(a.binds_dim,Some(0))
        || a.value_range.is_some() || n > 16 || b >= n || s.effects.access.len() != n
        || s.effects.null_slot_protected.len() != n
        || !matches!(s.domain.buffers[b].dtype,Storage::Bf16|Storage::F32)
        || !matches!(s.numerics.min_acc_dtype,Storage::F32)
        || !matches!(s.numerics.mode,Mode::ExactAlgebraic) {
        return false;
    }
    if !matches!(s.effects.access[b],Access::InOut) && (!matches!(s.effects.access[b],Access::Out)
        || s.effects.null_slot_protected[b]) {
        return false;
    }
    let mut i = 0;
    while i < n
        invariant
            i <= n == s.domain.buffers@.len(),
            s.effects.access@.len() == n,
            1 <= d.max <= 32768,
            forall|j: int|
                0 <= j < i ==> domain::admissible(&#[trigger] s.domain.buffers@[j], d.max) && (j
                    != b ==> access_at(s, j) == Some(Access::In)),
        decreases n - i,
    {
        if (i != b && !matches!(s.effects.access[i],Access::In)) || !domain::check(
            &s.domain.buffers[i],
            d.max,
        ) {
            return false;
        }
        i += 1;
    }
    proof {
        assert forall|j: int| 0 <= j < n && j != b implies #[trigger] access_at(s, j) == Some(
            Access::In,
        ) by {
            assert(domain::admissible(&s.domain.buffers@[j], d.max));
        }
        assert(single_output(s));
    }
    check_spec_well_formed(s).is_ok()
}

proof fn witness(s: &OpSpec)
    requires
        valid(s),
    ensures
        input_domain_nonempty(s),
{
    hide(well_formed);
    let n = s.domain.dims@[0].min as int;
    let dims = |_: u32| n;
    let inp = InputState {
        dims,
        scalar_bits: |_: u32| n,
        tensors: |b: u32|
            {
                let decl = s.domain.buffers@[b as int];
                samples::tensor(&decl, shape(decl.shape@, dims))
            },
    };
    domain::u32_value(n);
    assert(scalar_input_ok(s, &inp, 0));
    assert(dim_assignment_ok(s, &inp, 0));
    assert forall|i: int| 0 <= i < s.domain.buffers@.len() implies #[trigger] buffer_input_ok(
        s,
        &inp,
        i,
    ) by {
        let b = &s.domain.buffers@[i];
        assert(domain::admissible(b, s.domain.dims@[0].max));
        samples::realize(b, s.domain.dims@[0].max, dims);
        assert(positive(shape(b.shape@, dims)));
        assert(i as u32 as int == i);
        assert(access_at(s, i) is Some);
    }
    assert(domain_assumptions(s, &inp));
    assert(constraints_hold(s, &inp));
}

pub proof fn dimensions(s: &OpSpec, inp: &InputState)
    requires
        valid(s),
        input_valid(s, inp),
    ensures
        1 <= (inp.dims)(0) <= s.domain.dims@[0].max <= 32768,
        binding::fits(s, inp),
{
    hide(well_formed);
    assert(dim_assignment_ok(s, inp, 0));
    assert forall|i: int| 0 <= i < s.domain.buffers@.len() implies size(
        #[trigger] buffer_shape(s, inp, i),
    ) <= 4294967296 by {
        let b = s.domain.buffers@[i];
        assert(domain::admissible(&b, s.domain.dims@[0].max));
        assert(size(shape(b.shape@, inp.dims)) <= 4294967296);
    }
}

pub proof fn begin(h: Grid)
    requires
        valid(&h.s),
        g::binding(&h.s, &h.l, &h.inp, h.base, h.mem),
        h.contexts().len() > 0,
    ensures
        h.bound(),
        1 <= (h.inp.dims)(0) <= 32768,
{
    hide(well_formed);
    reveal(g::binding);
    assert(h.c().params_u64 == h.base.params_u64);
    assert forall|b: u32| b < h.s.domain.buffers@.len() implies #[trigger] g::buffer_interval(
        &h.s,
        &h.l,
        &h.inp,
        h.c(),
        b,
    ) by {
        assert(g::buffer_interval(&h.s, &h.l, &h.inp, h.base, b));
    }
    dimensions(&h.s, &h.inp);
}

pub open spec fn finished(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    c: Seq<ThreadContext>,
    mem: Map<int, int>,
) -> bool {
    outputs_defined(s, inp) && g::execution(s, p, l, inp, c, mem)
}

pub open spec fn executed(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch) -> bool {
    forall|
        inp: InputState,
        base: ThreadContext,
        mem: Map<int, int>,
        choices: spec_fn(nat, nat) -> int,
    | #[trigger]
        g::binding(s, l, &inp, base, mem) ==> finished(
            s,
            p,
            l,
            &inp,
            #[trigger] g::grid_contexts(l, &inp, base, choices),
            mem,
        )
}

pub proof fn certify(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch, warp: bool)
    requires
        valid(s),
        launch::ready(s, p, l, warp),
        executed(s, p, l),
    ensures
        kernel_satisfies_spec(s, p, l),
{
    hide(well_formed);
    hide(outputs_defined);
    witness(s);
    assert forall|inp: InputState| #[trigger] input_valid(s, &inp) implies exists|
        c: ThreadContext,
        mem: Map<int, int>,
    |
        g::binding(s, l, &inp, c, mem) by {
        dimensions(s, &inp);
        binding::realize(s, l, &inp);
    }
    assert forall|inp: InputState|
        domain_assumptions(s, &inp) && constraints_hold(s, &inp) implies outputs_defined(
        s,
        &inp,
    ) by {
        assert(input_valid(s, &inp));
        let (base, mem) = choose|base: ThreadContext, mem: Map<int, int>|
            g::binding(s, l, &inp, base, mem);
        let choices = |_: nat, _: nat| 0int;
        assert(finished(s, p, l, &inp, g::grid_contexts(l, &inp, base, choices), mem));
    }
    assert(spec_valid(s));
    assert(g::kernel_satisfies_spec(s, p, l));
}

} // verus!
