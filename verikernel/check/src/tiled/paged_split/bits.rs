//! The page, group and split decompositions are exact unsigned operations.
use crate::tiled::tail_gemm::{grid::*, index::*, op::*, trace::*};

verus! {

proof fn zero(x: int, n: nat)
    ensures
        spec_and_low(x, 0, n) == 0,
    decreases n,
{
    if n > 0 {
        zero(x / 2, (n - 1) as nat);
    }
}

pub proof fn parts(x: int)
    requires
        0 <= x < 4096,
    ensures
        spec_and_b32(x, 1) == x % 2,
        spec_shr_u32(x, 1) == x / 2,
        spec_and_b32(x, 15) == x % 16,
        spec_shr_u32(x, 4) == x / 16,
{
    reveal_with_fuel(spec_and_low, 5);
    reveal_with_fuel(spec_shr_iter, 5);
    zero(x / 2, 31);
    zero(x / 2 / 2 / 2 / 2, 28);
    assert(x % 16 == x % 2 + 2 * (x / 2 % 8));
    assert(x / 2 % 8 == x / 2 % 2 + 2 * (x / 2 / 2 % 4));
    assert(x / 2 / 2 % 4 == x / 2 / 2 % 2 + 2 * (x / 2 / 2 / 2 % 2));
}

pub proof fn first_lane(ec: Context, z: Trace) -> (u: Trace)
    requires
        runs(ec, z, Op::Below(6, 4, 1)),
        uses(z, 4),
        z.st.p.len() > 6,
        0 <= reg(z, 4),
    ensures
        ec.trace_at(u),
        u == moved(z, spec_set_p(z.st, 6, reg(z, 4) == 0)),
{
    state(ec, z);
    silent(ec, z, spec_with_pc(spec_set_p(z.st, 6, reg(z, 4) == 0), z.st.pc + 1))
}

} // verus!
