//! Physical responses at a reached CTA work fetch. Barrier service owns
//! the dynamic issue, not the choice stream. The stream supplies only a
//! preference among legal numerical replies and cannot synthesize a step.
use crate::ir::*;
use crate::launch::{placement, CoreLaunch};
use crate::operational::*;
use crate::satisfaction::grouped::barrier::*;
use crate::satisfaction::grouped::publication::*;
use crate::warp::matrix::values::*;
use crate::warp::rounds::{
    words::{self, *},
    *,
};
use vstd::prelude::*;

verus! {

pub ghost struct Reply {
    pub warp: WarpState,
    pub packed: Seq<Packed>,
    pub event: Option<Access>,
}

/// No schedule or visibility premise is hidden inside a response. The
/// caller supplies the exact images released at the current arrival count.
pub open spec fn evaluate(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    g: int,
    x: Local,
    bits: Map<int, u16>,
    values: MatrixValues,
    want: choices::Request,
) -> Option<Reply> {
    let c = crate::satisfaction::grouped::members(b.contexts, g);
    let w = x.group.warp;
    if !at_work(b, g, x) || !placement::admissible(l, p) || c[0].target_arch != l.target_arch
        || values.packed.len() != 32 {
        None
    } else {
        match b.lines[w.threads[0].pc as int] {
            FlatPtxLine::Inst {
                inst: KernelInst::SmemBase { .. },
            } => match placement::smem_base_step(l, p, b.lines, c, w) {
                Some(warp) => Some(
                    Reply { warp, packed: words::advance(b.lines, w, values.packed), event: None },
                ),
                None => None,
            },
            FlatPtxLine::Inst { inst: KernelInst::StMatrixX4B16 { .. } }
            | FlatPtxLine::Inst {
                inst: KernelInst::LdMatrixX4B16 { .. },
            } => match placement::matrix::step(l, p, b.lines, c, w, bits, values) {
                Some(t) => Some(
                    Reply {
                        warp: t.physical.warp,
                        packed: t.values.packed,
                        event: Some(record(x.visits.len(), t.physical, t.values.shared)),
                    },
                ),
                None => None,
            },
            _ => choices::resolve(b.lines, c, w, values.packed, want),
        }
    }
}

} // verus!
/// An unrestricted physical result-bank request per dynamic warp issue.
/// Invalid requests cannot fault a ready operation or filter inputs. The
/// bank never carries ideal values, operands, PCs, addresses or event data.
pub mod choices {
    use super::*;
    use crate::hardware::scalar::packed;
    use crate::warp::product;

    use vstd::prelude::*;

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

} // verus!
}

/// A successful work fetch advances all lanes without changing their global images.
pub mod frame {
    use super::*;
    use crate::hardware::scalar::packed;
    use crate::warp::{matrix, product};

    use vstd::prelude::*;

    verus! {

/// Physical R destinations of a work fetch, including address aliases on x4 loads.
pub open spec fn defines_r(inst: KernelInst, id: int) -> bool {
    match inst {
        KernelInst::SmemBase { dst_r, .. } | KernelInst::CvtRnBf16x2F32 { dst_r, .. } => id
            == dst_r.id,
        KernelInst::LdMatrixX4B16 { dst_r4: d, .. } => id == d[0].id || id == d[1].id || id
            == d[2].id || id == d[3].id,
        _ => false,
    }
}

} // verus!
}
