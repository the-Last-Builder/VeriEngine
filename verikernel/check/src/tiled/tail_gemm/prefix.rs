//! Reference prefix construction and extension under a fixed async
//! service, memory image, and vector of numerical choices.
use super::identity_step::*;
use super::progress::*;
use super::simulation::*;
use verikernel_model::satisfaction::*;

verus! {

pub ghost struct Runs {
    pub b: Block,
    pub d: Change,
    pub p: KernelProgram,
    pub q: KernelProgram,
    pub mem: Map<int, int>,
}

impl Runs {
    pub open spec fn prefix(self, p: KernelProgram, s: Seq<CtaState>) -> bool {
        let b = self.b;
        cta_prefix(&b.s, &p, &b.l, &b.inp, b.svc, b.c, b.ctx, self.mem, s)
    }

    pub open spec fn reference(self) -> bool {
        forall|s: Seq<CtaState>| #[trigger]
            self.prefix(self.q, s) ==> {
                &&& self.b.safe(self.d.b, s.last())
                &&& live(self.b, self.d.b, s.last())
            }
    }

    pub open spec fn valid(self) -> bool {
        &&& self.d.valid() && self.d.a.scheduled()
        &&& self.d.a.lines == kernel_lines(&self.p) && self.d.b.lines == kernel_lines(&self.q)
        &&& self.b.ctx.len() == 128
        &&& spec_initial_state_for_program(&self.p, self.mem) == spec_initial_state_for_program(
            &self.q,
            self.mem,
        )
        &&& self.reference()
    }

    pub proof fn drop(self, s: Seq<CtaState>)
        requires
            self.valid(),
            self.prefix(self.p, s),
            s.len() >= 2,
        ensures
            self.prefix(self.p, s.drop_last()),
            self.b.step(self.d.a, s.drop_last().last(), s.last()),
    {
        reveal(cta_prefix);
        assert(s.drop_last().last() == s[s.len() - 2]);
        assert(s.last() == s[s.len() - 1]);
    }

    pub proof fn push(self, s: Seq<CtaState>, u: CtaState)
        requires
            self.valid(),
            self.prefix(self.q, s),
            self.b.step(self.d.b, s.last(), u),
        ensures
            self.prefix(self.q, s.push(u)),
            s.push(u).last() == u,
    {
        let b = self.b;
        let t = s.push(u);
        reveal(cta_prefix);
        assert forall|k: int| 0 <= k && k + 1 < t.len() implies b.step(
            self.d.b,
            #[trigger] t[k],
            t[k + 1],
        ) by {
            if k + 1 == s.len() {
                assert(t[k] == s.last());
            } else {
                assert(t[k] == s[k] && t[k + 1] == s[k + 1]);
            }
        }
    }

    pub open spec fn identities(self, x: CtaState, n: int) -> CtaState {
        CtaState {
            threads: Seq::new(
                128,
                |i: int|
                    if i < n {
                        advance(x.threads[i])
                    } else {
                        x.threads[i]
                    },
            ),
            ..x
        }
    }

    pub proof fn increment(self, s: Seq<CtaState>, pc: nat, n: int) -> (t: Seq<CtaState>)
        requires
            self.valid(),
            self.prefix(self.q, s),
            poised(s.last(), pc),
            self.d.b.extra(pc),
            0 <= n <= 128,
        ensures
            self.prefix(self.q, t),
            t.last() == self.identities(s.last(), n),
        decreases n,
    {
        let x = s.last();
        assert(self.b.safe(self.d.b, x));
        reveal(cta_state_safe);
        if n == 0 {
            assert(self.identities(x, n).threads =~= x.threads);
            s
        } else {
            let a = self.increment(s, pc, n - 1);
            let y = a.last();
            assert(y.threads[n - 1] == x.threads[n - 1]);
            can_advance(self.b, self.d.b, y, n - 1);
            let u = increment(y, n - 1);
            self.push(a, u);
            assert(self.identities(x, n).threads =~= u.threads);
            a.push(u)
        }
    }

    pub proof fn safe_path(self, s: Seq<CtaState>, e: Seq<CtaState>)
        requires
            self.valid(),
            self.prefix(self.q, s),
            self.b.extension(self.d.b, s.last(), e),
        ensures
            safe_path(self.b, self.d.b, e),
    {
        reveal(cta_prefix);
        let n = s.len() as int;
        assert forall|i: int| 0 <= i < e.len() implies self.b.safe(self.d.b, #[trigger] e[i]) by {
            let t = s + e.subrange(1, i + 1);
            assert(t.len() == n + i);
            assert forall|k: int| 0 <= k && k + 1 < t.len() implies self.b.step(
                self.d.b,
                #[trigger] t[k],
                t[k + 1],
            ) by {
                if k + 1 < n {
                    assert(t[k] == s[k] && t[k + 1] == s[k + 1]);
                } else {
                    assert(t[k] == e[k + 1 - n] && t[k + 1] == e[k + 2 - n]);
                    assert(self.b.step(self.d.b, e[k + 1 - n], e[k + 2 - n]));
                }
            }
            assert(self.prefix(self.q, t));
            assert(t.last() == e[i]);
        }
    }
}

} // verus!
