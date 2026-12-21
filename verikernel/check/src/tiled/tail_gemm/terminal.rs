//! Lift terminal CTAs pointwise. Equality of memory-event sequences and
//! ideal images preserves conflict freedom, output coverage and numerics.
use super::prefix::*;
use super::progress::*;
use super::simulation::*;
use verikernel_model::satisfaction::*;

verus! {

pub ghost struct Service {
    pub s: OpSpec,
    pub p: KernelProgram,
    pub q: KernelProgram,
    pub l: CoreLaunch,
    pub inp: InputState,
    pub ctx: Seq<ThreadContext>,
    pub mem: Map<int, int>,
    pub svc: AsyncService,
    pub d: Change,
}

pub type Family = Seq<Seq<CtaState>>;

pub open spec fn agrees(a: Family, b: Family) -> bool {
    &&& a.len() == b.len()
    &&& forall|i: int|
        0 <= i < a.len() ==> (#[trigger] a[i]).last().global_ideal == b[i].last().global_ideal
    &&& forall|i: int| 0 <= i < a.len() ==> (#[trigger] a[i]).last().events == b[i].last().events
}

pub proof fn merge(a: Family, b: Family)
    requires
        agrees(a, b),
        cta_global_ideal_unique(b),
    ensures
        cta_global_ideal_unique(a),
        merged_cta_global_ideal(a) == merged_cta_global_ideal(b),
    decreases a.len(),
{
    if a.len() > 0 {
        let n = a.len() - 1;
        assert(a.last() == a[n] && b.last() == b[n]);
        assert(agrees(a.drop_last(), b.drop_last()));
        assert forall|i: int, j: int, h: int|
            #![trigger b.drop_last()[i].last().global_ideal.dom().contains(h),b.drop_last()[j].last().global_ideal.dom().contains(h)]
            0 <= i < n && 0 <= j < n && i != j implies !(
        b.drop_last()[i].last().global_ideal.dom().contains(h)
            && b.drop_last()[j].last().global_ideal.dom().contains(h)) by {
            assert(b.drop_last()[i] == b[i] && b.drop_last()[j] == b[j]);
        }
        merge(a.drop_last(), b.drop_last());
    }
    assert forall|i: int, j: int, h: int|
        #![trigger a[i].last().global_ideal.dom().contains(h),a[j].last().global_ideal.dom().contains(h)]
        0 <= i < a.len() && 0 <= j < a.len() && i != j implies !(
    a[i].last().global_ideal.dom().contains(h) && a[j].last().global_ideal.dom().contains(h)) by {
        assert(!(b[i].last().global_ideal.dom().contains(h)
            && b[j].last().global_ideal.dom().contains(h)));
    }
}

impl Service {
    pub open spec fn valid(self) -> bool {
        &&& self.d.valid() && self.d.a.scheduled()
        &&& self.d.a.lines == kernel_lines(&self.p) && self.d.b.lines == kernel_lines(&self.q)
        &&& block_threads(&self.l) == 128
        &&& spec_initial_state_for_program(&self.p, self.mem) == spec_initial_state_for_program(
            &self.q,
            self.mem,
        )
        &&& self.execution(self.q)
    }

    pub open spec fn execution(self, p: KernelProgram) -> bool {
        cta_service_execution(&self.s, &p, &self.l, &self.inp, self.ctx, self.mem, self.svc)
    }

    pub open spec fn terminal(self, p: KernelProgram, a: Family) -> bool {
        cta_terminal_family(&self.s, &p, &self.l, &self.inp, self.ctx, self.mem, self.svc, a)
    }

    pub open spec fn at(self, c: int) -> Runs {
        let b = Block {
            s: self.s,
            l: self.l,
            inp: self.inp,
            svc: self.svc,
            c,
            ctx: cta_members(&self.l, self.ctx, c),
        };
        Runs { b, d: self.d, p: self.p, q: self.q, mem: self.mem }
    }

    pub proof fn block(self, c: int)
        requires
            self.valid(),
            0 <= c < grid_ctas(&self.l, &self.inp),
        ensures
            self.at(c).valid(),
    {
        let r = self.at(c);
        let b = r.b;
        reveal(cta_service_execution);
        assert(self.ctx.len() == grid_ctas(&self.l, &self.inp) * 128);
        assert(b.ctx.len() == 128);
        assert forall|s: Seq<CtaState>| #[trigger] r.prefix(self.q, s) implies b.safe(
            self.d.b,
            s.last(),
        ) && live(b, self.d.b, s.last()) by {
            let e = choose|e: Seq<CtaState>| #[trigger]
                cta_extension(
                    &b.s,
                    &b.l,
                    &b.inp,
                    b.svc,
                    c,
                    b.place(),
                    self.d.b.lines,
                    b.ctx,
                    s.last(),
                    e,
                );
            assert(b.extension(self.d.b, s.last(), e));
        }
    }

    pub open spec fn corresponding(self, c: int, a: Family, t: Seq<CtaState>) -> bool {
        &&& self.at(c).prefix(self.q, t)
        &&& cta_terminal(self.d.b.lines, t.last())
        &&& a[c].last().events == t.last().events
        &&& a[c].last().global_ideal == t.last().global_ideal
    }

    pub proof fn family(self, a: Family) -> (b: Family)
        requires
            self.valid(),
            self.terminal(self.p, a),
        ensures
            self.terminal(self.q, b),
            agrees(a, b),
            cta_family_traces(&self.l, &self.inp, a) == cta_family_traces(&self.l, &self.inp, b),
    {
        reveal(cta_terminal_family);
        let b = Seq::new(
            a.len(),
            |c: int| choose|t: Seq<CtaState>| #[trigger] self.corresponding(c, a, t),
        );
        assert forall|c: int| 0 <= c < a.len() implies self.corresponding(
            c,
            a,
            #[trigger] b[c],
        ) by {
            self.block(c);
            let r = self.at(c);
            let x = a[c].last();
            r.match_prefix(a[c]);
            let (t, e, i) = choose|t: Seq<CtaState>, e: Epoch, i: nat| #[trigger]
                r.matched(x, t, e, i);
            let z = Sync { e, x, y: t.last() };
            z.terminal(self.d, i);
            assert(self.corresponding(c, a, t));
        }
        assert(agrees(a, b));
        assert(cta_family_traces(&self.l, &self.inp, a) =~= cta_family_traces(
            &self.l,
            &self.inp,
            b,
        ));
        b
    }
}

} // verus!
