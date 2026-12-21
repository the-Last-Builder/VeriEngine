//! The second pass gathers V under the same page predicate as K, from the
//! same physical head and logical token. The first pass reads no V data.
use super::arithmetic::*;
use super::domain::*;
use super::features;
use super::history::*;
use super::number::*;
use super::ownership::*;
use super::passes::*;
use super::tensors::*;
use super::visit::*;
use crate::tiled::tail_gemm::{floating::*, grid::*, index::*, load::*, op::*, store::*, trace::*};
use verikernel_model::operational::scalar::*;

verus! {

impl Visit {
    pub open spec fn scored(self, z: Trace) -> bool {
        let d = self.q().score;
        live(z, d) && value(z, d) == self.score()
    }

    pub open spec fn component(self, z: Trace) -> bool {
        live(z, 8) && value(z, 8) == raw(self.r().value(self.j))
    }
}

proof fn scale(v: Visit, z: Trace) -> (u: Trace)
    requires
        v.ok(),
        v.iteration(z, 128),
        v.stage(z, 29),
    ensures
        v.feature(u, 128),
        v.stage(u, 31),
        v.scored(u),
        v.keep(z, u),
{
    valid(v);
    reveal(scaled);
    dot(v);
    let ec = v.ec();
    let w = label(ec, z);
    let d = v.q().score;
    let op = F32Operand::Rounded { value: Constant::InvSqrt { n: 128 }, bits: 0x3db504f3 };
    let inst = KernelInst::MulRnF32 { dst_f: f(d), lhs_f: f(d), rhs_f32: op };
    let res = mul_rn_f32(v.arch(), v.dot(128).bits, 0x3db504f3);
    assert(Storage::F32.finite(0x3db504f3)) by {
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::F32.finite(0x3db504f3)) by (compute);
    }
    assert(spec_scalar_result(inst, v.arch(), w.st) == Ok(res)) by {
        reveal(spec_scalar_result);
    }
    let y = v.score().ideal;
    assert(ideal_transfer(inst, w.st, w.iv) == Some(write_ideal_reg(w.iv, f(d), Some(y))));
    let u = arithmetic(ec, w, inst, d, res, y);
    assert(word_at(u, d) == v.score().bits);
    preserved(w, u, d);
    u
}

proof fn gather(v: Visit, z: Trace) -> (u: Trace)
    requires
        v.ok(),
        v.second,
        v.feature(z, 128),
        v.stage(z, 31),
        v.scored(z),
    ensures
        v.stage(u, 35),
        v.component(u),
        v.scored(u),
        v.keep(z, u),
{
    reveal(Stage::code);
    reveal(super::program::weighted);
    valid(v);
    locations(v.l);
    let g = v.l.g;
    let r = v.r();
    let d = r.c;
    let j = v.j;
    let ec = v.ec();
    feature(v.l, 2, j, d);
    let w = index(ec, z, Op::Stride(20, 20, 128, 4), 20, r.block(j) * 128 + d);
    let w = address(ec, w, 18, 2, 20, 2);
    let u = bf16(g, v.l.t, w, r.feature(2, j, d), 8, 18);
    assert forall|a: u32| a < 8 && live(z, a) implies #[trigger] same(z, u, a) by {
        assert(u.st.f[a as int] == z.st.f[a as int]);
        assert(u.iv.regs.get(a) == z.iv.regs.get(a));
    }
    assert(same(z, u, 7));
    assert(same(z, u, 0) && same(z, u, 5) && same(z, u, 6));
    u
}

pub proof fn read(v: Visit, z: Trace) -> (u: Trace)
    requires
        v.ok(),
        v.stage(z, 3),
    ensures
        v.l.looping(u, v.j),
        u.st.pc == v.join() + 1,
        v.scored(u),
        v.keep(z, u),
        v.second ==> v.component(u),
{
    reveal(Stage::code);
    reveal(super::program::weighted);
    reveal(super::program::revisit);
    let a = features::execute(v, z);
    let b = scale(v, a);
    let c = if v.second {
        gather(v, b)
    } else {
        b
    };
    label(v.ec(), c)
}

} // verus!
