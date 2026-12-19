//! Address formation in the last four local selections of the released reader.
//! Other warps can be selected between any two of these entries.
use super::*;
use crate::warp::{self, rounds};

pub mod history;
pub mod issue;
mod round;

verus! {

pub ghost struct Registers {
    pub tile: Reg32,
    pub lane: Reg32,
    pub half: Reg32,
}

pub open spec fn committed(b: barrier::Cta, h: int, x: barrier::Local, y: barrier::Local) -> bool {
    &&& y.group.round == x.group.round + 1 && y.group.status is Ready
    &&& y.visits == x.visits
    &&& rounds::ordinary(
        b.lines,
        grouped::members(b.contexts, h),
        x.group.round,
        x.group.warp,
        y.group.warp,
    )
}

/// Index from the end of the observed path, with zero denoting the live
/// pre-load state rather than a further logged selection.
pub open spec fn before(load: Load, n: int) -> barrier::Local {
    let path = load.trace.paths[load.warp];
    if n == 0 {
        load.trace.live.xs[load.warp]
    } else {
        path[path.len() - n]
    }
}

/// The physical operands and fetches at entry, independent of any log.
pub open spec fn entry(
    b: barrier::Cta,
    h: int,
    x: barrier::Local,
    d: Reg32,
    dst: [Reg32; 4],
    base: int,
    r: Registers,
    rows: u32,
    cols: u32,
) -> bool {
    let w = x.group.warp;
    &&& 0 <= h < b.warps
    &&& rounds::participants(grouped::members(b.contexts, h))
    &&& x.group.status is Ready && rounds::full(w) && warp::warp_ready(b.lines, w.threads)
    &&& 0 <= base && base + 512 <= 4294967296
    &&& operands(b, w, w.threads[0].pc, d, dst, base, r, rows, cols)
}

/// The register bank and the code starting at `pc`. A preceding barrier
/// changes the program counter but leaves these operands untouched.
pub open spec fn operands(
    b: barrier::Cta,
    w: rounds::WarpState,
    pc: nat,
    d: Reg32,
    dst: [Reg32; 4],
    base: int,
    r: Registers,
    rows: u32,
    cols: u32,
) -> bool {
    let pc = pc as int;
    &&& d.id != r.tile.id && d.id != r.lane.id && d.id != r.half.id
    &&& forall|k: int|
        0 <= k < 32 ==> {
            let s = #[trigger] w.threads[k];
            &&& d.id < s.r.len() && r.half.id < s.r.len()
            &&& spec_current_r(s, r.tile) == Ok(base) && spec_current_r(s, r.lane) == Ok(k)
        }
    &&& pc + 4 < b.lines.len()
    &&& b.lines[pc] == (FlatPtxLine::Inst {
        inst: KernelInst::AndB32 { dst_r: d, src_r: r.lane, mask: rows },
    })
    &&& b.lines[pc + 1] == (FlatPtxLine::Inst {
        inst: KernelInst::MadLoU32 {
            dst_r: d,
            a_r: d,
            b_u32: U32Operand::Imm { val: 32 },
            c_r: r.tile,
        },
    })
    &&& b.lines[pc + 2] == (FlatPtxLine::Inst {
        inst: KernelInst::AndB32 { dst_r: r.half, src_r: r.lane, mask: cols },
    })
    &&& b.lines[pc + 3] == (FlatPtxLine::Inst {
        inst: KernelInst::AddU32 { dst_r: d, lhs_r: d, rhs_u32: U32Operand::Reg { reg: r.half } },
    })
    &&& b.lines[pc + 4] == (FlatPtxLine::Inst {
        inst: KernelInst::LdMatrixX4B16 { addr_r: d, dst_r4: dst, trans: false },
    })
}

pub open spec fn setup(
    b: barrier::Cta,
    load: Load,
    base: int,
    r: Registers,
    rows: u32,
    cols: u32,
) -> bool {
    let h = load.warp;
    &&& h < load.trace.paths.len() && h < load.trace.live.xs.len()
    &&& load.trace.paths[h].len() >= 4
    &&& entry(b, h, before(load, 4), load.addr, load.dst, base, r, rows, cols)
}

pub open spec fn slice(
    b: barrier::Cta,
    load: Load,
    base: int,
    r: Registers,
    rows: u32,
    cols: u32,
) -> bool {
    let h = load.warp;
    &&& setup(b, load, base, r, rows, cols)
    &&& forall|n: int|
        1 <= n <= 4 ==> #[trigger] barrier::step(b, h, before(load, n)) == before(load, n - 1)
}

pub open spec fn executed(b: barrier::Cta, load: Load) -> bool {
    &&& committed(b, load.warp, before(load, 4), before(load, 3))
    &&& committed(b, load.warp, before(load, 3), before(load, 2))
    &&& committed(b, load.warp, before(load, 2), before(load, 1))
    &&& committed(b, load.warp, before(load, 1), before(load, 0))
    &&& before(load, 0).group.warp.threads[0].pc == before(load, 4).group.warp.threads[0].pc + 4
}

proof fn lemma_execute(b: barrier::Cta, load: Load, base: int, r: Registers, rows: u32, cols: u32)
    requires
        slice(b, load, base, r, rows, cols),
    ensures
        executed(b, load),
        forall|k: int|
            0 <= k < 32 ==> #[trigger] spec_current_r(
                before(load, 0).group.warp.threads[k],
                load.addr,
            ) == Ok(
                spec_wrap32(spec_wrap32(base + 32 * spec_and_b32(k, rows)) + spec_and_b32(k, cols)),
            ),
{
    hide(committed);
    hide(barrier::step);
    hide(spec_state_well_formed);
    hide(spec_and_b32);
    hide(spec_wrap32);
    let h = load.warp;
    let d = load.addr;
    let x = before(load, 4);
    let y = before(load, 3);
    let z = before(load, 2);
    let u = before(load, 1);
    let t = before(load, 0);
    let row = |k: int| spec_and_b32(k, rows);
    let addr = |k: int| spec_wrap32(base + 32 * row(k));
    let half = |k: int| spec_and_b32(k, cols);
    let sum = |k: int| spec_wrap32(addr(k) + half(k));
    round::lemma_write(b, h, x, y, d, row);
    round::lemma_write(b, h, y, z, d, addr);
    round::lemma_write(b, h, z, u, r.half, half);
    round::lemma_write(b, h, u, t, d, sum);
}

proof fn zero(bits: nat)
    ensures
        spec_and_low(0, 0, bits) == 0,
    decreases bits,
{
    if bits > 0 {
        zero((bits - 1) as nat);
    }
}

proof fn masks(k: int)
    requires
        0 <= k < 32,
    ensures
        spec_and_b32(k, 15) == k % 16,
        spec_and_b32(k, 16) == 16 * (k / 16),
{
    zero(27);
    reveal_with_fuel(spec_and_low, 6);
}

/// Use the publication's actual program and the transfer's shared base.
pub proof fn lemma_providers(a: Fetch, q: Request, load: Load, r: Registers)
    requires
        slice(a.publication.cta, load, q.shared, r, 15, 16),
    ensures
        executed(a.publication.cta, load),
        providers(load, q.shared),
        forall|k: int| 0 <= k < 32 ==> q.shared <= #[trigger] start(q.shared, k) <= q.shared + 496,
{
    hide(spec_current_r);
    hide(executed);
    hide(barrier::step);
    lemma_execute(a.publication.cta, load, q.shared, r, 15, 16);
    let pre = before(load, 0).group.warp;
    assert forall|k: int|
        #![trigger spec_current_r(pre.threads[k], load.addr)]
        #![trigger start(q.shared, k)]
        0 <= k < 32 implies {
        &&& spec_current_r(pre.threads[k], load.addr) == Ok(start(q.shared, k))
        &&& q.shared <= start(q.shared, k) <= q.shared + 496
    } by {
        masks(k);
        assert(spec_wrap32(q.shared + 32 * (k % 16)) == q.shared + 32 * (k % 16));
        assert(spec_wrap32(start(q.shared, k)) == start(q.shared, k));
    }
}

/// Both malformed variants can execute successfully. Neither supplies the
/// right-hand half of row zero in physical lane 16.
proof fn wrong_offsets(b: barrier::Cta, load: Load, r: Registers, base: int, rows: u32, cols: u32)
    requires
        slice(b, load, base, r, rows, cols),
        (rows == 16 && cols == 15) || (rows == 15 && cols == 8),
    ensures
        executed(b, load),
        !providers(load, base),
{
    hide(spec_current_r);
    hide(executed);
    hide(barrier::step);
    lemma_execute(b, load, base, r, rows, cols);
    masks(16);
    assert(spec_and_b32(16, 8) == 0) by (compute);
    let s = before(load, 0).group.warp.threads[16];
    assert(spec_current_r(s, load.addr) != Ok(start(base, 16)));
}

} // verus!
