//! Exhaustive classification of CTA transitions in a single-consumer
//! TMA ring. There are no bulk stores or warp-scoped matrix instructions.
use super::load_service::*;
use super::rendezvous::*;
use super::simulation::*;
use verimath_model::analysis::Cut;

verus! {

impl Block {
    pub proof fn one(self, r: Ring, x: CtaState, y: CtaState, t: int)
        requires
            self.ctx.len() == 128,
            cta_state_shapes(x, 128),
            cta_state_shapes(y, 128),
            0 <= t < 128,
            self.single(r, x, y, t),
        ensures
            self.step(r, x, y),
    {
        reveal(cta_step);
    }

    pub proof fn group(self, r: Ring, x: CtaState, y: CtaState, i: nat)
        requires
            self.ctx.len() == 128,
            cta_state_shapes(x, 128),
            cta_state_shapes(y, 128),
            self.warpgroup(r, x, y, i),
        ensures
            self.step(r, x, y),
    {
        reveal(cta_step);
    }

    pub proof fn chunk(self, r: Ring, x: CtaState, y: CtaState, c: Chunk)
        requires
            self.ctx.len() == 128,
            cta_state_shapes(x, 128),
            cta_state_shapes(y, 128),
            c.step(self, x, y),
        ensures
            self.step(r, x, y),
    {
        reveal(cta_step);
    }

    pub proof fn scope(self, r: Ring, x: CtaState, y: CtaState, g: int, i: nat)
        requires
            x.threads.len() == 128,
            cta_step_warpgroup(&self.l, self.svc, self.c, self.place(), r.lines, x, y, g, i),
        ensures
            g == 0,
            i < r.lines.len(),
            poised(x, i),
            line_in_scope(r.at(i), CollectiveScope::Warpgroup),
    {
        reveal(cta_step_warpgroup);
        assert(x.threads.subrange(0, 128) =~= x.threads);
    }

    proof fn no_warp(self, r: Ring, x: CtaState, y: CtaState, g: int, i: nat)
        requires
            r.valid(),
            cta_step_warp(&self.l, self.svc, self.c, self.place(), r.lines, self.ctx, x, y, g, i),
        ensures
            false,
    {
        reveal(cta_step_warp);
        r.classify(i);
    }

    pub proof fn cases(self, r: Ring, x: CtaState, y: CtaState)
        requires
            self.ctx.len() == 128,
            r.valid(),
            r.legal(x),
            self.step(r, x, y),
        ensures
            cta_state_shapes(x, 128),
            cta_state_shapes(y, 128),
            (exists|t: int| 0 <= t < 128 && #[trigger] self.single(r, x, y, t)) || (exists|i: nat|
             #[trigger]
                self.warpgroup(r, x, y, i)) || (exists|chunk: Chunk| #[trigger]
                chunk.step(self, x, y)) || (exists|i: nat| #[trigger] barrier(r, x, y, i)),
    {
        let b = self;
        reveal(cta_step);
        reveal(cta_step_tma_store_read);
        reveal(cta_step_tma_retire);
        assert forall|g: int, i: nat|
            !(#[trigger] cta_step_warp(
                &b.l,
                b.svc,
                b.c,
                b.place(),
                r.lines,
                b.ctx,
                x,
                y,
                g,
                i,
            )) by {
            if cta_step_warp(&b.l, b.svc, b.c, b.place(), r.lines, b.ctx, x, y, g, i) {
                b.no_warp(r, x, y, g, i);
            }
        }
        if exists|g: int, i: nat| #[trigger]
            cta_step_warpgroup(&b.l, b.svc, b.c, b.place(), r.lines, x, y, g, i) {
            let (g, i) = choose|g: int, i: nat| #[trigger]
                cta_step_warpgroup(&b.l, b.svc, b.c, b.place(), r.lines, x, y, g, i);
            b.scope(r, x, y, g, i);
            assert(b.warpgroup(r, x, y, i));
        } else if exists|t: int|
            0 <= t < 128 && #[trigger] cta_step_single_thread(
                &b.s,
                &b.l,
                &b.inp,
                b.place(),
                r.lines,
                b.ctx,
                x,
                y,
                t,
            ) {
            let t = choose|t: int|
                0 <= t < 128 && #[trigger] cta_step_single_thread(
                    &b.s,
                    &b.l,
                    &b.inp,
                    b.place(),
                    r.lines,
                    b.ctx,
                    x,
                    y,
                    t,
                );
            assert(b.single(r, x, y, t));
        } else if exists|k: int, n: u32, v: Seq<MemoryEvent>| #[trigger]
            cta_step_tma_service(&b.s, &b.l, &b.inp, b.ctx, x, y, k, n, v) {
            let (idx, bytes, reads) = choose|k: int, n: u32, v: Seq<MemoryEvent>| #[trigger]
                cta_step_tma_service(&b.s, &b.l, &b.inp, b.ctx, x, y, k, n, v);
            assert((Chunk { idx, bytes, reads }).step(b, x, y));
        } else {
            let pc = x.threads[0].pc;
            let n = b.ctx.len();
            let merged_vc = vclock_join_range(x.vclock, 0, n as int, n);
            let merged_acq = tma_acq_join_range(x.tma_acquired, 0, n as int);
            assert(r.at(pc) == FlatPtxLine::Inst { inst: KernelInst::BarSync });
            assert(Seq::new(n, |t: int| vclock_tick(merged_vc, t)) =~= barrier_post(x, pc).vclock);
            assert(Seq::new(n, |_: int| merged_acq) =~= barrier_post(x, pc).tma_acquired);
            assert(barrier(r, x, y, pc));
        }
    }
}

} // verus!
