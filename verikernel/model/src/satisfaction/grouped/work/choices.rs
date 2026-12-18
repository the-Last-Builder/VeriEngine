//! An unrestricted physical result-bank request per dynamic warp issue.
//! Invalid requests cannot fault a ready operation or filter inputs. The
//! bank never carries ideal values, operands, PCs, addresses or event data.
use super::*;
use crate::hardware::scalar::packed;
use crate::warp::product;

verus! {

pub type Request = Seq<Seq<Option<int>>>;

/// Request the R bank after conversion or the F bank after accumulation.
pub open spec fn bank(f: FlatPtxLine, w: WarpState) -> Request {
    Seq::new(
        w.threads.len(),
        |i: int|
            if f matches FlatPtxLine::Inst { inst: KernelInst::CvtRnBf16x2F32 { .. } } {
                w.threads[i].r
            } else {
                w.threads[i].f
            },
    )
}

pub open spec fn allowed(
    lines: Seq<FlatPtxLine>,
    c: Seq<ThreadContext>,
    w: WarpState,
    v: Seq<Packed>,
    y: Reply,
) -> bool {
    &&& y.event is None && full(w) && w.threads[0].pc < lines.len()
    &&& match lines[w.threads[0].pc as int] {
        FlatPtxLine::Inst {
            inst: KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f },
        } => packed::step(lines, c, w, v, dst_r, hi_f, lo_f, y.warp, y.packed),
        FlatPtxLine::Inst { inst: KernelInst::MmaSyncBf16M16N8K16 { .. } } => product::round(
            lines,
            c,
            w,
            v,
            y.warp,
            y.packed,
        ),
        _ => false,
    }
}

/// Headroom is sufficient for progress. It is not an output filter.
pub open spec fn ready(
    lines: Seq<FlatPtxLine>,
    c: Seq<ThreadContext>,
    w: WarpState,
    v: Seq<Packed>,
) -> bool {
    &&& full(w) && w.threads[0].pc < lines.len()
    &&& match lines[w.threads[0].pc as int] {
        FlatPtxLine::Inst {
            inst: KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f },
        } => packed::ready(lines, c, w, v, dst_r, hi_f, lo_f),
        FlatPtxLine::Inst { inst: KernelInst::MmaSyncBf16M16N8K16 { .. } } => product::ready(
            lines,
            c,
            w,
            v,
        ),
        _ => false,
    }
}

pub open spec fn resolve(
    lines: Seq<FlatPtxLine>,
    c: Seq<ThreadContext>,
    w: WarpState,
    v: Seq<Packed>,
    want: Request,
) -> Option<Reply> {
    let requested = |y: Reply|
        allowed(lines, c, w, v, y) && bank(lines[w.threads[0].pc as int], y.warp) == want;
    if exists|y: Reply| #[trigger] requested(y) {
        Some(choose|y: Reply| #[trigger] requested(y))
    } else if exists|y: Reply| #[trigger] allowed(lines, c, w, v, y) {
        Some(choose|y: Reply| #[trigger] allowed(lines, c, w, v, y))
    } else {
        None
    }
}

pub proof fn lemma_resolve(
    lines: Seq<FlatPtxLine>,
    c: Seq<ThreadContext>,
    w: WarpState,
    v: Seq<Packed>,
    want: Request,
)
    ensures
        match resolve(lines, c, w, v, want) {
            Some(y) => allowed(lines, c, w, v, y),
            None => forall|y: Reply| !(#[trigger] allowed(lines, c, w, v, y)),
        },
{
    hide(allowed);
    hide(bank);
}

pub proof fn lemma_progress(
    lines: Seq<FlatPtxLine>,
    c: Seq<ThreadContext>,
    w: WarpState,
    v: Seq<Packed>,
    want: Request,
)
    requires
        ready(lines, c, w, v),
    ensures
        resolve(lines, c, w, v, want) is Some,
        allowed(lines, c, w, v, resolve(lines, c, w, v, want)->Some_0),
{
    hide(resolve);
    hide(packed::ready);
    hide(packed::step);
    hide(product::ready);
    hide(product::round);
    let (warp, after) = match lines[w.threads[0].pc as int] {
        FlatPtxLine::Inst {
            inst: KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f },
        } => packed::lemma_progress(lines, c, w, v, dst_r, hi_f, lo_f),
        _ => (product::lemma_progress(lines, c, w, v), v),
    };
    lemma_resolve(lines, c, w, v, want);
    assert(allowed(lines, c, w, v, Reply { warp, packed: after, event: None }));
}

/// At fixed inputs the entire reply, including overrides and the unchanged
/// banks, is determined by the selected physical result bank.
proof fn unique(
    lines: Seq<FlatPtxLine>,
    c: Seq<ThreadContext>,
    w: WarpState,
    v: Seq<Packed>,
    x: Reply,
    y: Reply,
)
    requires
        allowed(lines, c, w, v, x),
        allowed(lines, c, w, v, y),
        bank(lines[w.threads[0].pc as int], x.warp) == bank(lines[w.threads[0].pc as int], y.warp),
    ensures
        x == y,
{
    hide(packed::ready);
    hide(packed::response);
    hide(packed::project);
    hide(product::ideal_inputs);
    hide(product::ideal_commit);
    hide(crate::warp::mma_step);
    hide(crate::warp::at_mma);
    let f = lines[w.threads[0].pc as int];
    assert forall|l: int| 0 <= l < 32 implies #[trigger] x.warp.threads[l] == y.warp.threads[l] by {
        assert(bank(f, x.warp)[l] == bank(f, y.warp)[l]);
        match f {
            FlatPtxLine::Inst { inst: KernelInst::CvtRnBf16x2F32 { dst_r, .. } } => {
                assert(spec_current_r(x.warp.threads[l], dst_r) == spec_current_r(
                    y.warp.threads[l],
                    dst_r,
                ));
            },
            _ => {
                product::lemma_frame(lines, c, w, v, x.warp, x.packed, l);
                product::lemma_frame(lines, c, w, v, y.warp, y.packed, l);
            },
        }
    }
    assert(x.warp.threads =~= y.warp.threads);
    assert(x.packed =~= y.packed) by {
        assert forall|l: int| 0 <= l < 32 implies #[trigger] x.packed[l] == y.packed[l] by {
            assert(x.warp.threads[l] == y.warp.threads[l]);
        }
    }
}

/// Every allowed joint result occurs for a request, including simultaneous
/// updates to four destinations and aliases of the old accumulator.
pub proof fn lemma_select(
    lines: Seq<FlatPtxLine>,
    c: Seq<ThreadContext>,
    w: WarpState,
    v: Seq<Packed>,
    y: Reply,
)
    requires
        allowed(lines, c, w, v, y),
    ensures
        resolve(lines, c, w, v, bank(lines[w.threads[0].pc as int], y.warp)) == Some(y),
{
    hide(allowed);
    hide(bank);
    let want = bank(lines[w.threads[0].pc as int], y.warp);
    let requested = |x: Reply|
        allowed(lines, c, w, v, x) && bank(lines[w.threads[0].pc as int], x.warp) == want;
    assert(requested(y));
    let x = choose|x: Reply| #[trigger] requested(x);
    unique(lines, c, w, v, x, y);
}

} // verus!
