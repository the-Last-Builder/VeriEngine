//! One resolved 16-byte row of one CTA. Index the full executed instruction
//! stream of each warp, not just its memory operations. The physical round
//! also counts control steps, so it need not equal the instruction index.
use super::*;
use crate::satisfaction::grouped::barrier;

pub mod visibility;

verus! {

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Site {
    pub warp: usize,
    pub round: usize,
    pub pc: usize,
    pub generation: usize,
    pub index: usize,
}

/// The consumer supplies the actual aligned row starts attempted at each
/// instruction, before any test of initialization, success or data values.
pub ghost struct History {
    pub ops: Seq<KernelInst>,
    pub sites: Seq<Site>,
    pub rows: Seq<Set<u32>>,
}

pub open spec fn at(h: History, s: Site) -> bool {
    &&& s.index < h.ops.len() && s.index < h.sites.len()
    &&& h.sites[s.index as int] == s
}

pub open spec fn op(hs: Seq<History>, s: Site) -> KernelInst {
    hs[s.warp as int].ops[s.index as int]
}

pub open spec fn attempted(hs: Seq<History>, a: u32, s: Site) -> bool {
    &&& s.warp < hs.len() && at(hs[s.warp as int], s)
    &&& s.index < hs[s.warp as int].rows.len()
    &&& hs[s.warp as int].rows[s.index as int].contains(a)
}

pub open spec fn arrival(h: History, b: Site) -> bool {
    at(h, b) && h.ops[b.index as int] is BarSync
}

pub open spec fn joined(h: History, g: int, k: usize, pc: usize) -> bool {
    exists|b: Site| #[trigger] arrival(h, b) && b.warp == g && b.generation == k && b.pc == pc
}

pub open spec fn rendezvous(hs: Seq<History>, k: usize, pc: usize) -> bool {
    &&& 1 <= hs.len() <= 32
    &&& forall|g: int| 0 <= g < hs.len() ==> joined(#[trigger] hs[g], g, k, pc)
}

/// Matching visits must come from the same reached locals. A list of
/// instruction streams alone does not prove launch width or participation.
pub proof fn lemma_release(
    hs: Seq<History>,
    k: usize,
    pc: usize,
    cta: barrier::Cta,
    xs: Seq<barrier::Local>,
)
    requires
        rendezvous(hs, k, pc),
        barrier::fixed(cta),
        xs.len() == hs.len() == cta.warps,
        forall|g: int, b: Site|
            0 <= g < hs.len() && b.warp == g && #[trigger] arrival(hs[g], b) ==> {
                &&& b.generation < xs[g].visits.len()
                &&& xs[g].visits[b.generation as int] == b.pc
            },
    ensures
        barrier::released(cta, xs, k as int, pc as nat),
{
    assert forall|g: int| 0 <= g < xs.len() implies {
        let v = (#[trigger] xs[g]).visits;
        &&& k < v.len() && v[k as int] == pc
    } by {
        let b = choose|b: Site| #[trigger]
            arrival(hs[g], b) && b.warp == g && b.generation == k && b.pc == pc;
    }
}

pub open spec fn before(s: Site, t: Site) -> bool {
    s.warp == t.warp && s.generation == t.generation && s.index < t.index && s.round < t.round
}

pub open spec fn published(hs: Seq<History>, w: Site) -> bool {
    exists|f: Site, b: Site|
        #![trigger at(hs[w.warp as int], f), arrival(hs[w.warp as int], b)]
        before(w, f) && before(f, b) && at(hs[w.warp as int], f) && op(
            hs,
            f,
        ) is FenceProxyAsyncSharedCta && arrival(hs[w.warp as int], b) && rendezvous(
            hs,
            w.generation,
            b.pc,
        )
}

/// The witnessing wait must be in the issuing stream, no later than this
/// generation's arrival. BarSync itself cannot witness `guaranteed`.
pub open spec fn finished(hs: Seq<History>, r: Site) -> bool {
    exists|b: Site| #[trigger]
        arrival(hs[r.warp as int], b) && before(r, b) && rendezvous(hs, r.generation, b.pc)
            && guaranteed(hs[r.warp as int].ops.take(b.index + 1), r.index as int)
}

pub open spec fn writes(hs: Seq<History>, s: Site) -> bool {
    op(hs, s) is StMatrixX4B16
}

/// Select by physical order first; an older published writer cannot rescue
/// a more recent unproxied store, even if both write identical bytes.
pub open spec fn latest(hs: Seq<History>, past: Seq<Site>, w: Site) -> bool {
    &&& writes(hs, w)
    &&& exists|i: int|
        0 <= i < past.len() && #[trigger] past[i] == w && forall|j: int|
            i < j < past.len() ==> !writes(hs, #[trigger] past[j])
}

pub open spec fn source(hs: Seq<History>, past: Seq<Site>, r: Site, w: Site) -> bool {
    &&& latest(hs, past, w) && w.generation < r.generation
    &&& issue(op(hs, r)) ==> published(hs, w)
}

pub open spec fn ordered(hs: Seq<History>, past: Seq<Site>, s: Site) -> bool {
    if writes(hs, s) {
        forall|j: int|
            0 <= j < past.len() ==> {
                let p = #[trigger] past[j];
                &&& p.generation < s.generation
                &&& issue(op(hs, p)) ==> finished(hs, p)
            }
    } else {
        &&& op(hs, s) is LdMatrixX4B16 || issue(op(hs, s))
        &&& exists|w: Site| #[trigger] source(hs, past, s, w)
        &&& forall|j: int|
            0 <= j < past.len() && writes(hs, #[trigger] past[j]) ==> past[j].generation
                < s.generation
    }
}

/// `events` is the projection of the attempted history onto this row in
/// service order, not a list of successful loads. A consumer must prove
/// completeness of that projection and the address and barrier facts.
pub open spec fn safe(hs: Seq<History>, a: u32, events: Seq<Site>) -> bool {
    &&& a % 16 == 0
    &&& forall|i: int|
        0 <= i < events.len() ==> {
            let s = #[trigger] events[i];
            &&& attempted(hs, a, s) && ordered(hs, events.take(i), s)
        }
}

pub proof fn lemma_append(hs: Seq<History>, a: u32, past: Seq<Site>, s: Site, w: Site)
    requires
        safe(hs, a, past),
        attempted(hs, a, s),
        ordered(hs, past, s),
        if writes(hs, s) {
            w == s
        } else {
            latest(hs, past, w)
        },
    ensures
        safe(hs, a, past.push(s)),
        latest(hs, past.push(s), w),
{
    let next = past.push(s);
    let end = past.len() as int;
    assert forall|i: int| 0 <= i < next.len() implies {
        let p = #[trigger] next[i];
        &&& attempted(hs, a, p) && ordered(hs, next.take(i), p)
    } by {
        if i < end {
            assert(next[i] == past[i]);
            assert(next.take(i) =~= past.take(i));
        } else {
            assert(next.take(i) =~= past);
        }
    }
    let i = if writes(hs, s) {
        end
    } else {
        choose|i: int|
            0 <= i < past.len() && #[trigger] past[i] == w && forall|j: int|
                i < j < past.len() ==> !writes(hs, #[trigger] past[j])
    };
    assert(next[i] == w);
    assert forall|j: int| i < j < next.len() implies !writes(hs, #[trigger] next[j]) by {
        if j < end {
            assert(next[j] == past[j]);
        }
    }
}

} // verus!
