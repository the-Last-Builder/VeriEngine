//! Exact integers, predicates, relative pointers and opaque packed words for one thread.
//! Intermediate pointers can be unaligned. Resolution uses the declared element width.
use verikernel_model::effects::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::{placement, CmpOp, CoreLaunch, CoreParamDecl};
use verikernel_model::operational::*;
use verikernel_model::satisfaction::*;
use verimath_check::graph::domain::*;
use verimath_check::numerics::affine::Cell;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::{Extent, OpSpec, Storage};
use vstd::prelude::*;

mod bits;
pub mod coordinate;
pub mod descriptor;
mod encoding;
pub mod family;
pub mod shared;

verus! {

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Slot {
    Integer(u32),
    Shared { region: u32, offset: u32 },
    Encoded { region: u32, offset: u32, field: encoding::Field },
    Packed,
}

#[derive(Copy, Clone)]
enum Word {
    Integer(u64),
    Pointer { buffer: u32, offset: u64 },
}

/// A relative descriptor cannot be read as an ordinary integer or global address.
#[derive(Copy, Clone)]
enum Wide {
    Plain(Word),
    Descriptor { region: u32, relative: u64 },
}

pub struct AddrBank {
    r: Vec<Option<Slot>>,
    rd: Vec<Option<Wide>>,
    p: Vec<Option<bool>>,
}

spec fn span(s: &OpSpec, b: u32) -> int {
    element::address(buffer_dtype_at(s, b as int), 0, vector_len(s, b as int))
}

spec fn valid(s: &OpSpec, w: Word) -> bool {
    match w {
        Word::Integer(_) => true,
        Word::Pointer { buffer, offset } => buffer < s.domain.buffers@.len() && offset < span(
            s,
            buffer,
        ),
    }
}

spec fn value(ctx: ThreadContext, w: Word) -> int {
    match w {
        Word::Integer(n) => n as int,
        Word::Pointer { buffer, offset } => ctx.params_u64[buffer] as int + offset as int,
    }
}

/// The initial binding fixes these facts even after the kernel has changed memory.
spec fn bases(s: &OpSpec, ctx: ThreadContext) -> bool {
    &&& forall|b: u32|
        b < s.domain.buffers@.len() ==> {
            &&& ctx.params_u64.dom().contains(b)
            &&& (#[trigger] ctx.params_u64[b]) as int + span(s, b) <= 18446744073709551616
        }
}

/// Exact integer, global pointer and predicate projection. A placement-dependent
/// word or packed pair is initialized but does not supply a scalar integer.
pub closed spec fn represented(
    s: &OpSpec,
    bank: &AddrBank,
    ctx: ThreadContext,
    pre: ThreadState,
) -> bool {
    &&& bank.r@.len() == pre.r.len()
    &&& bank.rd@.len() == pre.rd.len()
    &&& bank.p@ == pre.p
    &&& forall|i: int|
        0 <= i < bank.r@.len() ==> match #[trigger] bank.r@[i] {
            Some(Slot::Integer(n)) => pre.r[i] == Some(n as int),
            Some(Slot::Shared { .. })
            | Some(Slot::Encoded { .. })
            | Some(Slot::Packed) => pre.r[i] is Some,
            None => pre.r[i] == None,
        }
    &&& forall|i: int|
        0 <= i < bank.rd@.len() ==> match #[trigger] bank.rd@[i] {
            Some(Wide::Plain(w)) => valid(s, w) && pre.rd[i] == Some(value(ctx, w)),
            Some(Wide::Descriptor { .. }) => pre.rd[i] is Some,
            None => pre.rd[i] == None,
        }
}

/// Specialize the projection to the actual binding of each live shared symbol.
/// Packed bits are accounted for by the companion that tracks their two values.
pub open spec fn placed(
    s: &OpSpec,
    l: &CoreLaunch,
    p: placement::Placement,
    bank: &AddrBank,
    ctx: ThreadContext,
    pre: ThreadState,
) -> bool {
    &&& represented(s, bank, ctx, pre)
    &&& shared_values(l, p, bank, pre.r)
    &&& installed(l, p, bank, pre.rd)
}

pub closed spec fn installed(
    l: &CoreLaunch,
    p: placement::Placement,
    bank: &AddrBank,
    raw: Seq<Option<int>>,
) -> bool {
    forall|i: int|
        0 <= i < bank.rd@.len() ==> match #[trigger] bank.rd@[i] {
            Some(Wide::Descriptor { region, relative }) => {
                let r = placement::binding(l, p, region);
                &&& r is Some
                &&& raw[i] == Some(
                    placement::descriptor::placed_word(r->Some_0.base, relative as int),
                )
            },
            _ => true,
        }
}

pub closed spec fn shared_values(
    l: &CoreLaunch,
    p: placement::Placement,
    bank: &AddrBank,
    raw: Seq<Option<int>>,
) -> bool {
    &&& raw.len() == bank.r@.len()
    &&& forall|i: int|
        0 <= i < bank.r@.len() ==> match #[trigger] bank.r@[i] {
            Some(Slot::Shared { region, offset }) => {
                let r = placement::binding(l, p, region);
                &&& r is Some
                &&& offset < r->Some_0.bytes
                &&& r->Some_0.base + offset < 4294967296
                &&& raw[i] == Some(r->Some_0.base + offset)
            },
            Some(Slot::Encoded { region, offset, field }) => {
                let r = placement::binding(l, p, region);
                &&& r is Some
                &&& offset < 262144 && offset % 16 == 0
                &&& r->Some_0.base + offset < 4294967296
                &&& raw[i] == Some(encoding::bits_at(r->Some_0.base + offset, field))
            },
            _ => true,
        }
}

pub proof fn lemma_frame(
    s: &OpSpec,
    bank: &AddrBank,
    ctx: ThreadContext,
    pre: ThreadState,
    post: ThreadState,
)
    requires
        represented(s, bank, ctx, pre),
        post.r == pre.r,
        post.rd == pre.rd,
        post.p == pre.p,
    ensures
        represented(s, bank, ctx, post),
        forall|l: &CoreLaunch, p: placement::Placement| #[trigger]
            placed(s, l, p, bank, ctx, pre) ==> placed(s, l, p, bank, ctx, post),
{
}

pub closed spec fn blank(bank: &AddrBank, r: u32, rd: u32, p: u32) -> bool {
    &&& bank.p@ == spec_uninit_preds(p)
    &&& bank.r@.len() == r
    &&& bank.rd@.len() == rd
    &&& forall|i: int| 0 <= i < r ==> #[trigger] bank.r@[i] == None
    &&& forall|i: int| 0 <= i < rd ==> #[trigger] bank.rd@[i] == None
}

fn slots<T>(n: u32) -> (v: Vec<Option<T>>)
    ensures
        v@.len() == n,
        forall|i: int| 0 <= i < n ==> #[trigger] v@[i] == None,
{
    let mut v = Vec::new();
    while v.len() < n as usize
        invariant
            v.len() <= n,
            forall|i: int| 0 <= i < v.len() ==> #[trigger] v@[i] == None,
        decreases n - v.len(),
    {
        v.push(None);
    }
    v
}

/// Allocate after checking the program's register budget.
pub fn empty(r: u32, rd: u32, p: u32) -> (bank: AddrBank)
    ensures
        blank(&bank, r, rd, p),
{
    let preds = slots::<bool>(p);
    assert(preds@ =~= spec_uninit_preds(p));
    AddrBank { r: slots(r), rd: slots(rd), p: preds }
}

pub proof fn lemma_empty(
    s: &OpSpec,
    bank: &AddrBank,
    ctx: ThreadContext,
    pre: ThreadState,
    r: u32,
    rd: u32,
    p: u32,
)
    requires
        blank(bank, r, rd, p),
        pre.p == spec_uninit_preds(p),
        pre.r == spec_uninit_ints(r),
        pre.rd == spec_uninit_ints(rd),
    ensures
        represented(s, bank, ctx, pre),
        forall|l: &CoreLaunch, q: placement::Placement| #[trigger] placed(s, l, q, bank, ctx, pre),
{
}

pub(super) closed spec fn predicate_value(bank: &AddrBank, reg: Pred) -> Option<bool> {
    if reg.id < bank.p@.len() {
        bank.p@[reg.id as int]
    } else {
        None
    }
}

pub(super) fn predicate(bank: &AddrBank, reg: Pred) -> (out: Option<bool>)
    ensures
        out == predicate_value(bank, reg),
{
    if (reg.id as usize) < bank.p.len() {
        bank.p[reg.id as usize]
    } else {
        None
    }
}

pub(super) proof fn lemma_predicate(
    s: &OpSpec,
    bank: &AddrBank,
    ctx: ThreadContext,
    pre: ThreadState,
    reg: Pred,
)
    requires
        represented(s, bank, ctx, pre),
    ensures
        match predicate_value(bank, reg) {
            Some(bit) => spec_current_p(pre, reg) == Ok(bit),
            None => spec_current_p(pre, reg) is Err,
        },
{
}

pub closed spec fn resolves(s: &OpSpec, bank: &AddrBank, reg: Reg64, d: Storage, c: Cell) -> bool {
    &&& c.buffer < s.domain.buffers@.len()
    &&& element::supported(d)
    &&& buffer_dtype_at(s, c.buffer as int) == d
    &&& reg.id < bank.rd@.len()
    &&& bank.rd@[reg.id as int] == Some(
        Wide::Plain(
            Word::Pointer {
                buffer: c.buffer,
                offset: element::address(d, 0, c.index as int) as u64,
            },
        ),
    )
}

/// Resolve a pointer in the storage requested by the instruction. Byte
/// alignment alone cannot distinguish formats or justify permissions.
pub fn cell(s: &OpSpec, bank: &AddrBank, reg: Reg64, d: Storage) -> (res: Option<Cell>)
    ensures
        res is Some ==> resolves(s, bank, reg, d, res->Some_0),
{
    if reg.id as usize >= bank.rd.len() {
        return None;
    }
    let Some(Wide::Plain(Word::Pointer { buffer, offset })) = bank.rd[reg.id as usize] else {
        return None;
    };
    if buffer as usize >= s.domain.buffers.len() {
        return None;
    }
    let index = match (s.domain.buffers[buffer as usize].dtype, d) {
        (Storage::F32, Storage::F32) if offset % 4 == 0 => offset / 4,
        (Storage::Bf16, Storage::Bf16) if offset % 2 == 0 => offset / 2,
        _ => return None,
    };
    if index > u32::MAX as u64 {
        return None;
    }
    Some(Cell { buffer, index: index as u32 })
}

pub proof fn lemma_cell(
    s: &OpSpec,
    bank: &AddrBank,
    ctx: ThreadContext,
    pre: ThreadState,
    reg: Reg64,
    d: Storage,
    c: Cell,
)
    requires
        static_vectors(s),
        represented(s, bank, ctx, pre),
        resolves(s, bank, reg, d, c),
    ensures
        c.buffer < s.domain.buffers@.len(),
        c.index < vector_len(s, c.buffer as int),
        element::supported(d),
        buffer_dtype_at(s, c.buffer as int) == d,
        spec_current_rd(pre, reg) == Ok(element::at(s, ctx, c.buffer, seq![c.index as int])),
{
    let offset = element::address(d, 0, c.index as int);
    assert(valid(s, Word::Pointer { buffer: c.buffer, offset: offset as u64 }));
    if d is F32 {
    } else {
        assert(d is Bf16);
    }
}

fn slot(bank: &AddrBank, reg: Reg32) -> (res: Option<Slot>)
    ensures
        res is Some ==> reg.id < bank.r@.len() && bank.r@[reg.id as int] == res,
{
    if (reg.id as usize) < bank.r.len() {
        bank.r[reg.id as usize]
    } else {
        None
    }
}

fn read_r(bank: &AddrBank, op: U32Operand) -> (res: Option<u32>)
    ensures
        res is Some ==> match op {
            U32Operand::Imm { val } => res == Some(val),
            U32Operand::Reg { reg } => reg.id < bank.r@.len() && bank.r@[reg.id as int] == Some(
                Slot::Integer(res->Some_0),
            ),
        },
{
    match op {
        U32Operand::Imm { val } => Some(val),
        U32Operand::Reg { reg } => match slot(bank, reg) {
            Some(Slot::Integer(n)) => Some(n),
            _ => None,
        },
    }
}

fn read_rd(bank: &AddrBank, reg: Reg64) -> (res: Option<Word>)
    ensures
        res is Some ==> reg.id < bank.rd@.len() && bank.rd@[reg.id as int] == Some(
            Wide::Plain(res->Some_0),
        ),
{
    if (reg.id as usize) < bank.rd.len() {
        let Wide::Plain(w) = bank.rd[reg.id as usize]? else { return None };
        Some(w)
    } else {
        None
    }
}

fn special(coords: ThreadCoords, reg: SpecialReg) -> (n: u32)
    ensures
        n == spec_read_special(coords, reg),
{
    match reg {
        SpecialReg::TidX => coords.tid_x,
        SpecialReg::TidY => coords.tid_y,
        SpecialReg::TidZ => coords.tid_z,
        SpecialReg::LaneId => coords.lane_id,
        SpecialReg::CtaIdX => coords.cta_x,
        SpecialReg::CtaIdY => coords.cta_y,
        SpecialReg::CtaIdZ => coords.cta_z,
        SpecialReg::NCtaIdX => coords.ncta_x,
        SpecialReg::NCtaIdY => coords.ncta_y,
        SpecialReg::NCtaIdZ => coords.ncta_z,
    }
}

fn pointer(s: &OpSpec, buffer: u32, offset: u64) -> (res: Option<Word>)
    ensures
        res is Some ==> valid(s, res->Some_0) && res->Some_0 == (Word::Pointer { buffer, offset }),
{
    if buffer as usize >= s.domain.buffers.len() {
        return None;
    }
    let decl = &s.domain.buffers[buffer as usize];
    if decl.shape.len() != 1 {
        return None;
    }
    let Extent::Const { val } = decl.shape[0] else {
        return None;
    };
    if val > 4294967296 {
        return None;
    }
    match decl.dtype {
        Storage::F32 if offset / 4 < val => Some(Word::Pointer { buffer, offset }),
        Storage::Bf16 if offset / 2 < val => Some(Word::Pointer { buffer, offset }),
        _ => None,
    }
}

fn add(s: &OpSpec, a: Word, b: Word) -> (res: Option<Word>)
    ensures
        res is Some ==> valid(s, res->Some_0),
        res is Some ==> forall|ctx: ThreadContext| #[trigger]
            bases(s, ctx) ==> value(ctx, res->Some_0) == spec_wrap64(value(ctx, a) + value(ctx, b)),
{
    let (base, n) = match (a, b) {
        (Word::Pointer { .. }, Word::Pointer { .. }) => return None,
        (x, Word::Integer(n)) | (Word::Integer(n), x) => (x, n),
    };
    let result = match base {
        Word::Integer(x) => Word::Integer(x.checked_add(n)?),
        Word::Pointer { buffer, offset } => pointer(s, buffer, offset.checked_add(n)?)?,
    };
    proof {
        assert forall|ctx: ThreadContext| #[trigger] bases(s, ctx) implies value(ctx, result)
            == spec_wrap64(value(ctx, a) + value(ctx, b)) by {
            let sum = value(ctx, a) + value(ctx, b);
            assert(sum == value(ctx, result));
            assert(0 <= sum < 18446744073709551616);
            vstd::arithmetic::div_mod::lemma_small_mod(sum as nat, 18446744073709551616);
        }
    }
    Some(result)
}

fn wide(a: u32, b: u32) -> (n: u64)
    ensures
        n == spec_wrap64(a * b),
        n == a * b <= 18446744065119617025,
{
    proof {
        assert(0 <= a * b <= 18446744065119617025) by (nonlinear_arith)
            requires
                0 <= a <= 4294967295,
                0 <= b <= 4294967295,
        ;
        vstd::arithmetic::div_mod::lemma_small_mod((a * b) as nat, 18446744073709551616);
    }
    a as u64 * b as u64
}

/// PTX explicitly keeps the low word. Compute in u64 before reducing; even
/// (2^32 - 1)^2 + (2^32 - 1) fits. Pointer arithmetic remains checked separately.
fn low(n: u64) -> (word: u32)
    ensures
        word == spec_wrap32(n as int),
{
    (n % 4294967296) as u32
}

fn difference(a: u32, b: u32) -> (word: u32)
    ensures
        word == spec_wrap32(a - b),
{
    low(4294967296 + a as u64 - b as u64)
}

fn operands(bank: &AddrBank, lhs: Reg32, rhs: U32Operand) -> (pair: Option<(u32, u32)>)
    ensures
        pair is Some ==> {
            let (a, b) = pair->Some_0;
            &&& lhs.id < bank.r@.len() && bank.r@[lhs.id as int] == Some(Slot::Integer(a))
            &&& match rhs {
                U32Operand::Imm { val } => b == val,
                U32Operand::Reg { reg } => reg.id < bank.r@.len() && bank.r@[reg.id as int] == Some(
                    Slot::Integer(b),
                ),
            }
        },
{
    Some((read_r(bank, U32Operand::Reg { reg: lhs })?, read_r(bank, rhs)?))
}

fn write_r(bank: &mut AddrBank, dst: Reg32, w: Slot) -> (ok: bool)
    ensures
        ok == (dst.id < old(bank).r@.len()),
        !ok ==> *final(bank) == *old(bank),
        ok ==> final(bank).r@ == old(bank).r@.update(dst.id as int, Some(w)),
        final(bank).rd == old(bank).rd,
        final(bank).p == old(bank).p,
{
    if dst.id as usize >= bank.r.len() {
        return false;
    }
    bank.r.set(dst.id as usize, Some(w));
    true
}

fn write_integer(s: &OpSpec, bank: &mut AddrBank, dst: Reg32, n: u32) -> (ok: bool)
    ensures
        !ok ==> *final(bank) == *old(bank),
        ok ==> dst.id < old(bank).r@.len(),
        final(bank).rd == old(bank).rd,
        ok ==> forall|ctx: ThreadContext, pre: ThreadState| #[trigger]
            represented(s, old(bank), ctx, pre) ==> represented(
                s,
                final(bank),
                ctx,
                spec_set_r(pre, dst.id, n as int),
            ),
        ok ==> forall|l: &CoreLaunch, p: placement::Placement, raw: Seq<Option<int>>| #[trigger]
            shared_values(l, p, old(bank), raw) ==> shared_values(
                l,
                p,
                final(bank),
                raw.update(dst.id as int, Some(n as int)),
            ),
{
    write_r(bank, dst, Slot::Integer(n))
}

fn write_rd(s: &OpSpec, bank: &mut AddrBank, dst: Reg64, w: Word) -> (ok: bool)
    requires
        valid(s, w),
    ensures
        ok ==> dst.id < old(bank).rd@.len(),
        ok ==> final(bank).rd@ == old(bank).rd@.update(dst.id as int, Some(Wide::Plain(w))),
        !ok ==> *final(bank) == *old(bank),
        forall|l: &CoreLaunch, p: placement::Placement, raw: Seq<Option<int>>| #[trigger]
            shared_values(l, p, old(bank), raw) ==> shared_values(l, p, final(bank), raw),
        ok ==> forall|ctx: ThreadContext, pre: ThreadState| #[trigger]
            represented(s, old(bank), ctx, pre) ==> represented(
                s,
                final(bank),
                ctx,
                spec_set_rd(pre, dst.id, value(ctx, w)),
            ),
{
    if dst.id as usize >= bank.rd.len() {
        return false;
    }
    bank.rd.set(dst.id as usize, Some(Wide::Plain(w)));
    true
}

fn compare(op: CmpOp, a: u32, b: u32) -> (bit: bool)
    ensures
        bit == spec_cmp(op, a as int, b as int),
{
    match op {
        CmpOp::Eq => a == b,
        CmpOp::Ne => a != b,
        CmpOp::Lt => a < b,
        CmpOp::Le => a <= b,
        CmpOp::Gt => a > b,
        CmpOp::Ge => a >= b,
    }
}

fn write_p(s: &OpSpec, bank: &mut AddrBank, dst: Pred, bit: bool) -> (ok: bool)
    ensures
        ok ==> dst.id < old(bank).p@.len(),
        final(bank).rd == old(bank).rd,
        !ok ==> *final(bank) == *old(bank),
        forall|l: &CoreLaunch, p: placement::Placement, raw: Seq<Option<int>>| #[trigger]
            shared_values(l, p, old(bank), raw) ==> shared_values(l, p, final(bank), raw),
        ok ==> forall|ctx: ThreadContext, pre: ThreadState| #[trigger]
            represented(s, old(bank), ctx, pre) ==> represented(
                s,
                final(bank),
                ctx,
                spec_set_p(pre, dst.id, bit),
            ),
{
    if dst.id as usize >= bank.p.len() {
        return false;
    }
    bank.p.set(dst.id as usize, Some(bit));
    true
}

pub closed spec fn transfer(
    s: &OpSpec,
    before: &AddrBank,
    after: &AddrBank,
    coords: ThreadCoords,
    inst: KernelInst,
) -> bool {
    &&& !(inst is LdGlobalF32 || inst is StGlobalF32 || inst is LdGlobalBf16ToF32
        || inst is StGlobalF32AsBf16)
    &&& forall|v: IdealValues, pre: ThreadState| #[trigger] ideal_transfer(inst, pre, v) == Some(v)
    &&& forall|ctx: ThreadContext, pre: ThreadState| #[trigger]
        represented(s, before, ctx, pre) && bases(s, ctx) && ctx.coords == coords ==> {
            let result = spec_exec_inst(inst, ctx, pre);
            &&& result is Ok
            &&& represented(s, after, ctx, result->Ok_0)
            &&& forall|l: &CoreLaunch, p: placement::Placement| #[trigger]
                shared_values(l, p, before, pre.r) ==> shared_values(l, p, after, result->Ok_0.r)
            &&& forall|j: int|
                0 <= j < after.rd@.len() && ((#[trigger] after.rd@[j]) matches Some(
                    Wide::Descriptor { .. },
                )) ==> {
                    &&& before.rd@[j] == after.rd@[j]
                    &&& pre.rd[j] == result->Ok_0.rd[j]
                }
            &&& result->Ok_0 == (ThreadState {
                r: result->Ok_0.r,
                rd: result->Ok_0.rd,
                p: result->Ok_0.p,
                ..pre
            })
            &&& !(inst is SetpU32) ==> result->Ok_0.p == pre.p
        }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Issue {
    Unresolved,
    Unsupported,
}

/// Read all sources before replacing the destination. Neither kind of
/// rejection is an execution counterexample.
pub(super) fn step(
    s: &OpSpec,
    bank: &mut AddrBank,
    coords: ThreadCoords,
    inst: &KernelInst,
) -> (result: Result<(), Issue>)
    ensures
        result is Ok ==> transfer(s, old(bank), final(bank), coords, *inst),
        result is Err ==> *final(bank) == *old(bank),
{
    hide(shared_values);
    let resolved = match inst {
        KernelInst::LoadParamU64 { dst_rd, param_id } => {
            let Some(w) = pointer(s, *param_id, 0) else {
                return Err(Issue::Unresolved);
            };
            write_rd(s, bank, *dst_rd, w)
        },
        KernelInst::ReadSpecial { dst_r, reg } => write_integer(
            s,
            bank,
            *dst_r,
            special(coords, *reg),
        ),
        KernelInst::MovU32 { dst_r, src_u32 } => {
            let Some(n) = read_r(bank, *src_u32) else {
                return Err(Issue::Unresolved);
            };
            write_integer(s, bank, *dst_r, n)
        },
        KernelInst::SetpU32 { dst_p, op, lhs_r, rhs_u32 } => {
            let Some((a, b)) = operands(bank, *lhs_r, *rhs_u32) else {
                return Err(Issue::Unresolved);
            };
            write_p(s, bank, *dst_p, compare(*op, a, b))
        },
        KernelInst::AddU32 { dst_r, lhs_r, rhs_u32 } => {
            let Some((a, b)) = operands(bank, *lhs_r, *rhs_u32) else {
                return Err(Issue::Unresolved);
            };
            write_integer(s, bank, *dst_r, low(a as u64 + b as u64))
        },
        KernelInst::SubU32 { dst_r, lhs_r, rhs_u32 } => {
            let Some((a, b)) = operands(bank, *lhs_r, *rhs_u32) else {
                return Err(Issue::Unresolved);
            };
            write_integer(s, bank, *dst_r, difference(a, b))
        },
        KernelInst::MulLoU32 { dst_r, lhs_r, rhs_u32 } => {
            let Some((a, b)) = operands(bank, *lhs_r, *rhs_u32) else {
                return Err(Issue::Unresolved);
            };
            write_integer(s, bank, *dst_r, low(wide(a, b)))
        },
        KernelInst::MadLoU32 { dst_r, a_r, b_u32, c_r } => {
            let Some((a, b)) = operands(bank, *a_r, *b_u32) else {
                return Err(Issue::Unresolved);
            };
            let Some(c) = read_r(bank, U32Operand::Reg { reg: *c_r }) else {
                return Err(Issue::Unresolved);
            };
            write_integer(s, bank, *dst_r, low(wide(a, b) + c as u64))
        },
        KernelInst::ShlB32 { dst_r, src_r, shift } => {
            let Some(a) = read_r(bank, U32Operand::Reg { reg: *src_r }) else {
                return Err(Issue::Unresolved);
            };
            write_integer(s, bank, *dst_r, bits::shl(a, *shift))
        },
        KernelInst::ShrU32 { dst_r, src_r, shift } => {
            let Some(a) = read_r(bank, U32Operand::Reg { reg: *src_r }) else {
                return Err(Issue::Unresolved);
            };
            write_integer(s, bank, *dst_r, bits::shr(a, *shift))
        },
        KernelInst::AndB32 { dst_r, src_r, mask } => {
            let Some(a) = read_r(bank, U32Operand::Reg { reg: *src_r }) else {
                return Err(Issue::Unresolved);
            };
            write_integer(s, bank, *dst_r, bits::and(a, *mask))
        },
        KernelInst::XorB32 { dst_r, lhs_r, rhs_u32 } => {
            let Some((a, b)) = operands(bank, *lhs_r, *rhs_u32) else {
                return Err(Issue::Unresolved);
            };
            write_integer(s, bank, *dst_r, bits::xor(a, b))
        },
        KernelInst::MulWideU32 { dst_rd, lhs_r, rhs_u32 } => {
            let Some((a, b)) = operands(bank, *lhs_r, *rhs_u32) else {
                return Err(Issue::Unresolved);
            };
            write_rd(s, bank, *dst_rd, Word::Integer(wide(a, b)))
        },
        KernelInst::AddU64Imm { dst_rd, lhs_rd, imm64 } => {
            let Some(a) = read_rd(bank, *lhs_rd) else {
                return Err(Issue::Unresolved);
            };
            let Some(w) = add(s, a, Word::Integer(*imm64)) else {
                return Err(Issue::Unresolved);
            };
            write_rd(s, bank, *dst_rd, w)
        },
        KernelInst::AddU64 { dst_rd, lhs_rd, rhs_rd } => {
            let Some(a) = read_rd(bank, *lhs_rd) else {
                return Err(Issue::Unresolved);
            };
            let Some(b) = read_rd(bank, *rhs_rd) else {
                return Err(Issue::Unresolved);
            };
            let Some(w) = add(s, a, b) else {
                return Err(Issue::Unresolved);
            };
            write_rd(s, bank, *dst_rd, w)
        },
        _ => return Err(Issue::Unsupported),
    };
    if resolved {
        Ok(())
    } else {
        Err(Issue::Unresolved)
    }
}

pub proof fn lemma_step(
    s: &OpSpec,
    before: &AddrBank,
    after: &AddrBank,
    inst: KernelInst,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    mem: Map<int, int>,
    pre: ThreadState,
    v: IdealValues,
)
    requires
        static_vectors(s),
        element::ownership::binding(s, inp, params, ctx, mem),
        represented(s, before, ctx, pre),
        transfer(s, before, after, ctx.coords, inst),
    ensures
        !(inst is LdGlobalF32 || inst is StGlobalF32 || inst is LdGlobalBf16ToF32
            || inst is StGlobalF32AsBf16),
        ideal_transfer(inst, pre, v) == Some(v),
        spec_exec_inst(inst, ctx, pre) is Ok,
        ({
            let post = spec_exec_inst(inst, ctx, pre)->Ok_0;
            &&& represented(s, after, ctx, post)
            &&& forall|l: &CoreLaunch, p: placement::Placement| #[trigger]
                placed(s, l, p, before, ctx, pre) ==> placed(s, l, p, after, ctx, post)
            &&& post.pc == pre.pc
            &&& post.scalar_ordinal == pre.scalar_ordinal
            &&& post.f == pre.f && post.h == pre.h && post.mem == pre.mem
            &&& !(inst is SetpU32) ==> post.p == pre.p
        }),
{
    hide(input_valid);
    assert forall|b: u32| b < s.domain.buffers@.len() implies {
        &&& ctx.params_u64.dom().contains(b)
        &&& (#[trigger] ctx.params_u64[b]) as int + span(s, b) <= 18446744073709551616
    } by {
        lemma_vector_shape(s, inp, b as int);
        assert(binding::interval(s, inp, ctx, b));
        assert(element::end(s, inp, ctx, b) == ctx.params_u64[b] as int + span(s, b));
    }
    assert(bases(s, ctx));
    let post = spec_exec_inst(inst, ctx, pre)->Ok_0;
    assert forall|l: &CoreLaunch, p: placement::Placement| #[trigger]
        placed(s, l, p, before, ctx, pre) implies placed(s, l, p, after, ctx, post) by {
        assert forall|j: int| 0 <= j < after.rd@.len() implies match #[trigger] after.rd@[j] {
            Some(Wide::Descriptor { region, relative }) => {
                let r = placement::binding(l, p, region);
                &&& r is Some
                &&& post.rd[j] == Some(
                    placement::descriptor::placed_word(r->Some_0.base, relative as int),
                )
            },
            _ => true,
        } by {
            if after.rd@[j] matches Some(Wide::Descriptor { .. }) {
                assert(before.rd@[j] == after.rd@[j]);
            }
        }
    }
}

/// An address calculation also succeeds on empty memory and leaves it empty.
/// A word load would fault there, and a successful store would initialize bytes.
proof fn lemma_no_word_access(inst: KernelInst, ctx: ThreadContext, pre: ThreadState)
    requires
        pre.mem == Map::empty(),
        spec_exec_inst(inst, ctx, pre) is Ok,
        spec_exec_inst(inst, ctx, pre)->Ok_0.mem == pre.mem,
    ensures
        word::spec_access(inst) is None,
{
    if let Some((reg, write, width)) = word::spec_access(inst) {
        let addr = word::spec_address(pre, reg, width)->Ok_0;
        if write {
            assert(spec_exec_inst(inst, ctx, pre)->Ok_0.mem.dom().contains(addr));
        } else {
            assert(spec_first_uninit_byte(pre.mem, addr, width) == Some(addr));
        }
    }
}

pub proof fn lemma_next(
    s: &OpSpec,
    before: &AddrBank,
    after: &AddrBank,
    inst: KernelInst,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    mem: Map<int, int>,
    pre: ThreadState,
    v: IdealValues,
    lines: Seq<FlatPtxLine>,
    index: nat,
)
    requires
        static_vectors(s),
        element::ownership::binding(s, inp, params, ctx, mem),
        represented(s, before, ctx, pre),
        transfer(s, before, after, ctx.coords, inst),
        pre.pc < lines.len(),
        lines[pre.pc as int] == (FlatPtxLine::Inst { inst }),
    ensures
        spec_step(lines, ctx, pre) is Next,
        spec_step_mem_event(lines, ctx, pre, index) == None,
        ideal_step(lines, ctx, pre, v) == Some(v),
        ({
            let post = spec_step(lines, ctx, pre)->Next_0;
            &&& represented(s, after, ctx, post)
            &&& forall|l: &CoreLaunch, p: placement::Placement| #[trigger]
                placed(s, l, p, before, ctx, pre) ==> placed(s, l, p, after, ctx, post)
            &&& post.pc == pre.pc + 1
            &&& post.scalar_ordinal == pre.scalar_ordinal
            &&& post.f == pre.f && post.h == pre.h && post.mem == pre.mem
            &&& !(inst is SetpU32) ==> post.p == pre.p
        }),
{
    hide(spec_exec_inst);
    lemma_step(s, before, after, inst, inp, params, ctx, mem, pre, v);
    let empty = ThreadState { mem: Map::empty(), ..pre };
    lemma_step(s, before, after, inst, inp, params, ctx, mem, empty, v);
    lemma_no_word_access(inst, ctx, empty);
    lemma_frame(
        s,
        after,
        ctx,
        spec_exec_inst(inst, ctx, pre)->Ok_0,
        spec_step(lines, ctx, pre)->Next_0,
    );
}

} // verus!
#[cfg(test)]
mod tests {
    use super::super::replay::unit_coords;
    use super::*;
    use verikernel_model::ir::KernelInst::*;
    use verikernel_model::launch::{CoreSharedDecl, DimExpr, SharedElemKind, TargetArch};
    use verimath_model::opspec::{Access, BufferDecl, Domain, Effects, Math, Mode, Numerics};

    const BASE: Reg64 = Reg64 { id: 2 };
    const TMP: Reg64 = Reg64 { id: 0 };
    const R: Reg32 = Reg32 { id: 1 };

    fn vectors() -> OpSpec {
        OpSpec {
            domain: Domain {
                dims: vec![],
                scalars: vec![],
                constraints: vec![],
                buffers: [2, 1 << 32]
                    .into_iter()
                    .map(|val| BufferDecl {
                        dtype: Storage::F32,
                        shape: vec![Extent::Const { val }],
                        value_range: None,
                        elem_invariant: None,
                    })
                    .collect(),
            },
            effects: Effects {
                access: vec![Access::In, Access::Out],
                null_slot_protected: vec![false, false],
            },
            math: Math {
                nodes: vec![],
                outputs: vec![],
            },
            numerics: Numerics {
                mode: Mode::ExactBitwise,
                min_acc_dtype: Storage::F32,
                require_finite: true,
                default_tolerance: None,
                output_tolerance: vec![],
            },
        }
    }

    fn launch() -> CoreLaunch {
        CoreLaunch {
            entry_name: b"k".to_vec(),
            target_arch: TargetArch::Sm90a,
            block: [32, 1, 1],
            grid: [DimExpr::Const { val: 1 }; 3],
            static_smem_bytes: 32,
            dynamic_smem_bytes: 0,
            max_smem_limit: 64,
            maxnreg: None,
            params: vec![],
            tensor_maps: vec![],
            shared_regions: [91, 7]
                .into_iter()
                .map(|region_id| CoreSharedDecl {
                    region_id,
                    name: format!("x{region_id}").into_bytes(),
                    align_bytes: 16,
                    elem_bytes: 1,
                    count: 16,
                    is_extern: false,
                    elem_kind: SharedElemKind::B8,
                })
                .collect(),
        }
    }

    #[test]
    fn descriptor_rows_come_from_the_complete_live_address_chain() {
        let s = vectors();
        let mut l = launch();
        l.shared_regions[1].count = 2112;
        l.static_smem_bytes = 2128;
        l.max_smem_limit = 2128;
        let lookup =
            |bank: &AddrBank, reg, row, k| descriptor::bind(&l, bank, reg, 64)?.key(row, k);
        let mask = |mask| AndB32 {
            dst_r: R,
            src_r: R,
            mask,
        };
        let shift = || ShrU32 {
            dst_r: R,
            src_r: R,
            shift: 4,
        };
        let widen = CvtU64U32 {
            dst_rd: BASE,
            src_r: R,
        };
        let fields = |dst_rd, imm64| OrB64Imm {
            dst_rd,
            src_rd: BASE,
            imm64,
        };
        for pair in [[shift(), mask(0x3fff)], [mask(0x3ffff), shift()]] {
            let mut b = empty(2, 3, 0);
            assert!(shared::install_base(&l, &mut b, R, 7));
            let add = |val| AddU32 {
                dst_r: R,
                lhs_r: R,
                rhs_u32: U32Operand::Imm { val },
            };
            assert!(shared::step(&l, &mut b, &add(1)));
            assert!(!shared::step(&l, &mut b, &pair[0]));
            assert!(shared::step(&l, &mut b, &add(63)));
            assert!(!shared::step(&l, &mut b, &mask(0x3fff)));
            assert!(shared::step(&l, &mut b, &pair[0]));
            assert!(!shared::step(&l, &mut b, &widen));
            assert!(shared::step(&l, &mut b, &pair[1]));
            assert_eq!(shared::relative(&l, &b, R, 1), None);
            assert!(shared::step(&l, &mut b, &widen));
            assert_eq!(lookup(&b, BASE, 0, 0), None);
            assert!(shared::step(&l, &mut b, &fields(BASE, 8 << 16)));
            assert!(!shared::step(&l, &mut b, &fields(BASE, 1)));
            assert!(shared::step(&l, &mut b, &fields(TMP, 16 << 32)));
            assert!(shared::install_packed(&mut b, R));
            assert!(!shared::step(&l, &mut b, &widen));
            assert_eq!(lookup(&b, TMP, 0, 0), Some((7, 64)));
            assert_eq!(lookup(&b, TMP, 0, 8), Some((7, 192)));
            assert_eq!(lookup(&b, TMP, 63, 15), Some((7, 2096)));
            assert_eq!(lookup(&b, TMP, 64, 0), None);
            assert_eq!(lookup(&b, BASE, 0, 0), None);
            assert_eq!(cell(&s, &b, TMP, Storage::F32), None);
            assert!(read_rd(&b, TMP).is_none());
            let load = LoadParamU64 {
                dst_rd: TMP,
                param_id: 0,
            };
            step(&s, &mut b, unit_coords(), &load).unwrap();
            assert_eq!(lookup(&b, TMP, 0, 0), None);
            assert_eq!(
                cell(&s, &b, TMP, Storage::F32),
                Some(Cell {
                    buffer: 0,
                    index: 0
                })
            );
            assert!(shared::step(
                &l,
                &mut b,
                &fields(TMP, (16 << 32) | (1 << 63))
            ));
            assert_eq!(lookup(&b, TMP, 0, 0), None);
            assert_eq!(cell(&s, &b, TMP, Storage::F32), None);
        }
    }

    #[test]
    fn specialized_overwrites_never_feed_scalar_reads_or_predicates() {
        let l = launch();
        let s = vectors();
        let mut bank = empty(2, 3, 2);
        let pred = Pred { id: 0 };
        let one = U32Operand::Imm { val: 1 };
        let reg = U32Operand::Reg { reg: R };
        let init = MovU32 {
            dst_r: R,
            src_u32: one,
        };
        let set = SetpU32 {
            dst_p: pred,
            op: CmpOp::Eq,
            lhs_r: R,
            rhs_u32: one,
        };
        for inst in [
            &init,
            &set,
            &LoadParamU64 {
                dst_rd: BASE,
                param_id: 1,
            },
        ] {
            step(&s, &mut bank, unit_coords(), inst).unwrap();
        }
        let integer = Reg32 { id: 0 };
        assert!(write_integer(&s, &mut bank, integer, 3));
        for packed in [false, true] {
            if packed {
                assert!(shared::install_packed(&mut bank, R));
                assert_eq!(shared::relative(&l, &bank, R, 1), None);
            } else {
                assert!(shared::install_base(&l, &mut bank, R, 7));
                assert_eq!(shared::relative(&l, &bank, R, 1), Some((7, 0)));
            }
            let before = slot(&bank, R);
            for inst in [
                AndB32 {
                    dst_r: R,
                    src_r: R,
                    mask: 0,
                },
                ShlB32 {
                    dst_r: R,
                    src_r: R,
                    shift: 32,
                },
                ShrU32 {
                    dst_r: R,
                    src_r: R,
                    shift: 0,
                },
                XorB32 {
                    dst_r: R,
                    lhs_r: R,
                    rhs_u32: one,
                },
                XorB32 {
                    dst_r: integer,
                    lhs_r: integer,
                    rhs_u32: reg,
                },
                SetpU32 {
                    dst_p: pred,
                    op: CmpOp::Ne,
                    lhs_r: R,
                    rhs_u32: one,
                },
                MovU32 {
                    dst_r: R,
                    src_u32: reg,
                },
                MulWideU32 {
                    dst_rd: BASE,
                    lhs_r: R,
                    rhs_u32: one,
                },
                AddU32 {
                    dst_r: R,
                    lhs_r: R,
                    rhs_u32: reg,
                },
            ] {
                assert_eq!(
                    step(&s, &mut bank, unit_coords(), &inst),
                    Err(Issue::Unresolved)
                );
            }
            assert_eq!(slot(&bank, R), before);
            assert_eq!(slot(&bank, integer), Some(Slot::Integer(3)));
            assert_eq!(predicate(&bank, pred), Some(true));
            assert_eq!(predicate(&bank, Pred { id: 1 }), None);
            assert_eq!(
                cell(&s, &bank, BASE, Storage::F32),
                Some(Cell {
                    buffer: 1,
                    index: 0
                })
            );
        }
        assert!(!shared::step(
            &l,
            &mut bank,
            &MovU32 {
                dst_r: R,
                src_u32: reg
            }
        ));
        step(&s, &mut bank, unit_coords(), &init).unwrap();
        assert_eq!(read_r(&bank, reg), Some(1));
        assert!(shared::install_packed(&mut bank, R));
        assert_eq!(read_r(&bank, reg), None);
        assert!(shared::install_base(&l, &mut bank, R, 91));
        step(&s, &mut bank, unit_coords(), &init).unwrap();
        assert_eq!(shared::relative(&l, &bank, R, 1), None);
        assert_eq!(read_r(&bank, reg), Some(1));
    }

    #[test]
    fn shared_arithmetic_reads_old_aliases_and_rejects_wrapping() {
        let s = vectors();
        let l = launch();
        let mut bank = empty(2, 0, 0);
        let index = Reg32 { id: 0 };
        let imm = |val| U32Operand::Imm { val };
        let reg = |reg| U32Operand::Reg { reg };
        let load_index = |bank: &mut AddrBank, val| {
            step(
                &s,
                bank,
                unit_coords(),
                &MovU32 {
                    dst_r: index,
                    src_u32: imm(val),
                },
            )
            .unwrap();
        };
        let mad = |b_u32| MadLoU32 {
            dst_r: R,
            a_r: index,
            b_u32,
            c_r: R,
        };
        let add = |rhs_u32| AddU32 {
            dst_r: R,
            lhs_r: R,
            rhs_u32,
        };
        assert!(shared::install_base(&l, &mut bank, R, 91));
        load_index(&mut bank, 2);
        for (inst, offset) in [
            (mad(imm(3)), 6),
            (mad(reg(index)), 10),
            (add(reg(index)), 12),
            (add(imm(1)), 13),
        ] {
            assert!(shared::step(&l, &mut bank, &inst));
            assert_eq!(shared::relative(&l, &bank, R, 1), Some((91, offset)));
        }
        let reverse = AddU32 {
            dst_r: index,
            lhs_r: index,
            rhs_u32: reg(R),
        };
        assert!(shared::step(&l, &mut bank, &reverse));
        assert_eq!(shared::relative(&l, &bank, index, 1), Some((91, 15)));
        assert_eq!(read_r(&bank, reg(index)), None);
        assert!(shared::step(
            &l,
            &mut bank,
            &MovU32 {
                dst_r: R,
                src_u32: reg(index)
            }
        ));
        assert!(!shared::step(&l, &mut bank, &add(reg(index))));
        load_index(&mut bank, 1 << 31);
        for inst in [add(imm(1)), add(imm(u32::MAX)), mad(imm(2)), mad(imm(1))] {
            assert!(!shared::step(&l, &mut bank, &inst));
            assert_eq!(shared::relative(&l, &bank, R, 1), Some((91, 15)));
        }
        assert!(shared::install_packed(&mut bank, index));
        assert!(!shared::step(&l, &mut bank, &add(reg(index))));
        assert!(!shared::step(&l, &mut bank, &mad(imm(0))));
    }

    #[test]
    fn shared_resolution_checks_destinations_symbols_and_declared_bytes() {
        let mut l = launch();
        let mut bank = empty(2, 0, 0);
        let bad = Reg32 { id: 2 };
        assert_eq!(shared::relative(&l, &bank, bad, 1), None);
        assert!(!shared::install_packed(&mut bank, bad));
        assert!(!shared::install_base(&l, &mut bank, bad, 91));
        assert!(shared::install_base(&l, &mut bank, R, 91));
        assert!(!shared::step(
            &l,
            &mut bank,
            &MovU32 {
                dst_r: bad,
                src_u32: U32Operand::Reg { reg: R }
            }
        ));
        assert!(!shared::install_base(&l, &mut bank, R, 1));
        assert_eq!(shared::relative(&l, &bank, R, 1), Some((91, 0)));
        assert_eq!(shared::relative(&l, &bank, R, 0), None);
        assert_eq!(shared::relative(&l, &bank, R, u32::MAX), None);
        l.shared_regions[0].is_extern = true;
        assert!(!shared::install_base(&l, &mut bank, R, 91));
        l.shared_regions[0].is_extern = false;
        l.shared_regions[0].elem_kind = SharedElemKind::F32;
        assert!(!shared::install_base(&l, &mut bank, R, 91));
        l.shared_regions[0].elem_kind = SharedElemKind::B8;
        l.shared_regions[0].count = 0;
        assert!(!shared::install_base(&l, &mut bank, R, 91));
        assert_eq!(shared::relative(&l, &bank, R, 1), None);
    }

    #[test]
    fn partial_word_and_wrapping_offsets_do_not_resolve() {
        let s = vectors();
        let mut bank = empty(0, 3, 0);
        let advance = |imm64| AddU64Imm {
            dst_rd: BASE,
            lhs_rd: BASE,
            imm64,
        };
        assert_eq!(
            step(
                &s,
                &mut bank,
                unit_coords(),
                &LoadParamU64 {
                    dst_rd: BASE,
                    param_id: 0
                }
            ),
            Ok(())
        );
        assert_eq!(step(&s, &mut bank, unit_coords(), &advance(3)), Ok(()));
        assert_eq!(cell(&s, &bank, BASE, Storage::F32), None);
        assert_eq!(step(&s, &mut bank, unit_coords(), &advance(1)), Ok(()));
        assert_eq!(
            cell(&s, &bank, BASE, Storage::F32),
            Some(Cell {
                buffer: 0,
                index: 1
            })
        );
        assert_eq!(
            step(&s, &mut bank, unit_coords(), &advance(4)),
            Err(Issue::Unresolved)
        );
        assert_eq!(
            step(&s, &mut bank, unit_coords(), &advance(u64::MAX - 3)),
            Err(Issue::Unresolved)
        );
    }

    #[test]
    fn declared_storage_governs_the_last_byte_and_last_cell() {
        let mut s = vectors();
        let mut bank = empty(0, 3, 0);
        let load = LoadParamU64 {
            dst_rd: BASE,
            param_id: 1,
        };
        let advance = |imm64| AddU64Imm {
            dst_rd: BASE,
            lhs_rd: BASE,
            imm64,
        };
        for (d, other, width) in [
            (Storage::F32, Storage::Bf16, 4u64),
            (Storage::Bf16, Storage::F32, 2),
        ] {
            s.domain.buffers[1].dtype = d;
            step(&s, &mut bank, unit_coords(), &load).unwrap();
            assert_eq!(cell(&s, &bank, BASE, other), None);
            let last = Cell {
                buffer: 1,
                index: u32::MAX,
            };
            step(
                &s,
                &mut bank,
                unit_coords(),
                &advance(width * u32::MAX as u64),
            )
            .unwrap();
            assert_eq!(cell(&s, &bank, BASE, d), Some(last));
            assert_eq!(
                step(&s, &mut bank, unit_coords(), &advance(width)),
                Err(Issue::Unresolved)
            );
            assert_eq!(
                step(&s, &mut bank, unit_coords(), &advance(u64::MAX)),
                Err(Issue::Unresolved)
            );
            assert_eq!(cell(&s, &bank, BASE, d), Some(last));
            step(&s, &mut bank, unit_coords(), &advance(width - 1)).unwrap();
            assert_eq!(cell(&s, &bank, BASE, d), None);
            assert_eq!(
                step(&s, &mut bank, unit_coords(), &advance(1)),
                Err(Issue::Unresolved)
            );
            assert_eq!(cell(&s, &bank, BASE, d), None);
        }
        s.domain.buffers[1].dtype = Storage::F16;
        assert_eq!(
            step(&s, &mut bank, unit_coords(), &load),
            Err(Issue::Unresolved)
        );
        s.domain.buffers[1].dtype = Storage::Bf16;
        for val in [0, 4294967297, u64::MAX] {
            s.domain.buffers[1].shape[0] = Extent::Const { val };
            assert_eq!(
                step(&s, &mut bank, unit_coords(), &load),
                Err(Issue::Unresolved)
            );
        }
    }

    #[test]
    fn halfword_resolution_uses_declared_format_and_full_offset() {
        let mut s = vectors();
        s.domain.buffers[0].dtype = Storage::Bf16;
        let mut bank = empty(0, 1, 0);
        let mut raw = |w| {
            bank.rd[0] = Some(w);
            for d in [Storage::Bf16, Storage::F16, Storage::F32] {
                assert_eq!(cell(&s, &bank, TMP, d), None);
            }
        };
        raw(Wide::Plain(Word::Integer(2)));
        raw(Wide::Descriptor {
            region: 0,
            relative: 0,
        });
        for offset in [1, 2u64 << 32, u64::MAX - 1] {
            raw(Wide::Plain(Word::Pointer { buffer: 0, offset }));
        }
        step(
            &s,
            &mut bank,
            unit_coords(),
            &LoadParamU64 {
                dst_rd: TMP,
                param_id: 0,
            },
        )
        .unwrap();
        for expected in [
            None,
            Some(Cell {
                buffer: 0,
                index: 1,
            }),
        ] {
            step(
                &s,
                &mut bank,
                unit_coords(),
                &AddU64Imm {
                    dst_rd: TMP,
                    lhs_rd: TMP,
                    imm64: 1,
                },
            )
            .unwrap();
            assert_eq!(cell(&s, &bank, TMP, Storage::Bf16), expected);
            assert_eq!(cell(&s, &bank, TMP, Storage::F16), None);
            assert_eq!(cell(&s, &bank, TMP, Storage::F32), None);
        }
    }

    #[test]
    fn reuse_across_banks_and_both_add_orders() {
        let s = vectors();
        let mut bank = empty(2, 3, 0);
        let product = MulWideU32 {
            dst_rd: TMP,
            lhs_r: R,
            rhs_u32: U32Operand::Imm { val: 4 },
        };
        assert_eq!(
            step(&s, &mut bank, unit_coords(), &product),
            Err(Issue::Unresolved)
        );
        assert_eq!(
            step(
                &s,
                &mut bank,
                unit_coords(),
                &LoadParamU64 {
                    dst_rd: BASE,
                    param_id: 1
                }
            ),
            Ok(())
        );
        assert_eq!(
            step(
                &s,
                &mut bank,
                unit_coords(),
                &MovU32 {
                    dst_r: R,
                    src_u32: U32Operand::Imm { val: u32::MAX }
                }
            ),
            Ok(())
        );
        assert_eq!(step(&s, &mut bank, unit_coords(), &product), Ok(()));
        assert_eq!(
            step(
                &s,
                &mut bank,
                unit_coords(),
                &AddU64 {
                    dst_rd: TMP,
                    lhs_rd: TMP,
                    rhs_rd: BASE
                }
            ),
            Ok(())
        );
        assert_eq!(
            cell(&s, &bank, TMP, Storage::F32),
            Some(Cell {
                buffer: 1,
                index: u32::MAX
            })
        );
        assert_eq!(
            step(
                &s,
                &mut bank,
                unit_coords(),
                &LoadParamU64 {
                    dst_rd: BASE,
                    param_id: 0
                }
            ),
            Ok(())
        );
        assert_eq!(
            step(
                &s,
                &mut bank,
                unit_coords(),
                &AddU64 {
                    dst_rd: BASE,
                    lhs_rd: BASE,
                    rhs_rd: TMP
                }
            ),
            Err(Issue::Unresolved)
        );
        assert_eq!(
            step(
                &s,
                &mut bank,
                unit_coords(),
                &ReadSpecial {
                    dst_r: R,
                    reg: SpecialReg::NCtaIdZ
                }
            ),
            Ok(())
        );
        assert_eq!(step(&s, &mut bank, unit_coords(), &product), Ok(()));
        assert_eq!(cell(&s, &bank, TMP, Storage::F32), None);
        assert_eq!(
            step(
                &s,
                &mut bank,
                unit_coords(),
                &AddU64 {
                    dst_rd: BASE,
                    lhs_rd: BASE,
                    rhs_rd: TMP
                }
            ),
            Ok(())
        );
        assert_eq!(
            cell(&s, &bank, BASE, Storage::F32),
            Some(Cell {
                buffer: 0,
                index: 1
            })
        );
    }

    #[test]
    fn all_special_registers_use_the_supplied_fields() {
        let s = vectors();
        let mut bank = empty(2, 0, 0);
        let coords = ThreadCoords {
            tid_x: 32,
            tid_y: 1,
            tid_z: 2,
            lane_id: 3,
            cta_x: 4,
            cta_y: 5,
            cta_z: 6,
            ncta_x: 7,
            ncta_y: 8,
            ncta_z: 9,
        };
        use SpecialReg::*;
        for (reg, expected) in [
            (TidX, 32),
            (TidY, 1),
            (TidZ, 2),
            (LaneId, 3),
            (CtaIdX, 4),
            (CtaIdY, 5),
            (CtaIdZ, 6),
            (NCtaIdX, 7),
            (NCtaIdY, 8),
            (NCtaIdZ, 9),
        ] {
            assert_eq!(
                step(&s, &mut bank, coords, &ReadSpecial { dst_r: R, reg }),
                Ok(())
            );
            assert_eq!(read_r(&bank, U32Operand::Reg { reg: R }), Some(expected));
        }
    }

    #[test]
    fn unsigned_predicates_compare_both_operand_forms_and_overwrite() {
        let s = vectors();
        let mut bank = empty(2, 0, 2);
        let dst_p = Pred { id: 1 };
        let other = Reg32 { id: 0 };
        let imm = |val| U32Operand::Imm { val };
        let run = |bank: &mut AddrBank, inst| step(&s, bank, unit_coords(), &inst).unwrap();
        for (a, b) in [(0, u32::MAX), (u32::MAX, 0), (u32::MAX, u32::MAX)] {
            for (dst_r, val) in [(R, a), (other, b)] {
                run(
                    &mut bank,
                    MovU32 {
                        dst_r,
                        src_u32: imm(val),
                    },
                );
            }
            for (op, expected) in [
                (CmpOp::Eq, a == b),
                (CmpOp::Ne, a != b),
                (CmpOp::Lt, a < b),
                (CmpOp::Le, a <= b),
                (CmpOp::Gt, a > b),
                (CmpOp::Ge, a >= b),
            ] {
                for rhs_u32 in [imm(b), U32Operand::Reg { reg: other }] {
                    run(
                        &mut bank,
                        SetpU32 {
                            dst_p,
                            op,
                            lhs_r: R,
                            rhs_u32,
                        },
                    );
                    assert_eq!(predicate(&bank, dst_p), Some(expected));
                    assert_eq!(predicate(&bank, Pred { id: 0 }), None);
                }
            }
        }
    }

    #[test]
    fn predicate_survives_wrapping_latch_and_unresolved_writes() {
        let s = vectors();
        let mut bank = empty(2, 0, 1);
        let p = Pred { id: 0 };
        let foreign = Pred { id: 1 };
        let undef = Reg32 { id: 0 };
        let imm = |val| U32Operand::Imm { val };
        let set = |dst_p, lhs_r, rhs_u32| SetpU32 {
            dst_p,
            op: CmpOp::Eq,
            lhs_r,
            rhs_u32,
        };
        assert_eq!(predicate(&bank, p), None);
        assert_eq!(predicate(&bank, foreign), None);
        for inst in [
            MovU32 {
                dst_r: R,
                src_u32: imm(u32::MAX),
            },
            set(p, R, imm(u32::MAX)),
            AddU32 {
                dst_r: R,
                lhs_r: R,
                rhs_u32: imm(1),
            },
        ] {
            step(&s, &mut bank, unit_coords(), &inst).unwrap();
        }
        assert_eq!(read_r(&bank, U32Operand::Reg { reg: R }), Some(0));
        assert_eq!(predicate(&bank, p), Some(true));
        for inst in [
            set(foreign, R, imm(1)),
            set(p, undef, imm(1)),
            set(p, R, U32Operand::Reg { reg: undef }),
            set(
                p,
                R,
                U32Operand::Reg {
                    reg: Reg32 { id: 2 },
                },
            ),
        ] {
            assert_eq!(
                step(&s, &mut bank, unit_coords(), &inst),
                Err(Issue::Unresolved)
            );
            assert_eq!(predicate(&bank, p), Some(true));
        }
        step(&s, &mut bank, unit_coords(), &set(p, R, imm(u32::MAX))).unwrap();
        assert_eq!(predicate(&bank, p), Some(false));
    }

    #[test]
    fn low_word_arithmetic_reads_all_sources_before_overwriting() {
        let s = vectors();
        let mut bank = empty(2, 0, 0);
        let reg = U32Operand::Reg { reg: R };
        let imm = |val| U32Operand::Imm { val };
        for (inst, expected) in [
            (
                MovU32 {
                    dst_r: R,
                    src_u32: imm(u32::MAX - 1),
                },
                u32::MAX - 1,
            ),
            (
                AddU32 {
                    dst_r: R,
                    lhs_r: R,
                    rhs_u32: imm(1),
                },
                u32::MAX,
            ),
            (
                MadLoU32 {
                    dst_r: R,
                    a_r: R,
                    b_u32: reg,
                    c_r: R,
                },
                0,
            ),
            (
                SubU32 {
                    dst_r: R,
                    lhs_r: R,
                    rhs_u32: imm(1),
                },
                u32::MAX,
            ),
            (
                AddU32 {
                    dst_r: R,
                    lhs_r: R,
                    rhs_u32: reg,
                },
                u32::MAX - 1,
            ),
            (
                MulLoU32 {
                    dst_r: R,
                    lhs_r: R,
                    rhs_u32: reg,
                },
                4,
            ),
            (
                MadLoU32 {
                    dst_r: R,
                    a_r: R,
                    b_u32: imm(33),
                    c_r: R,
                },
                136,
            ),
            (
                MulLoU32 {
                    dst_r: R,
                    lhs_r: R,
                    rhs_u32: imm(2),
                },
                272,
            ),
            (
                SubU32 {
                    dst_r: R,
                    lhs_r: R,
                    rhs_u32: reg,
                },
                0,
            ),
        ] {
            assert_eq!(step(&s, &mut bank, unit_coords(), &inst), Ok(()));
            assert_eq!(read_r(&bank, U32Operand::Reg { reg: R }), Some(expected));
        }
    }

    #[test]
    fn shifts_discard_bits_and_do_not_mask_the_count() {
        let s = vectors();
        let mut bank = empty(2, 0, 0);
        let word = 0x8000_0003;
        for (shift, left, right) in [
            (0, word, word),
            (1, 6, 0x4000_0001),
            (31, 0x8000_0000, 1),
            (32, 0, 0),
            (33, 0, 0),
            (u32::MAX, 0, 0),
        ] {
            for (inst, expected) in [
                (
                    ShlB32 {
                        dst_r: R,
                        src_r: R,
                        shift,
                    },
                    left,
                ),
                (
                    ShrU32 {
                        dst_r: R,
                        src_r: R,
                        shift,
                    },
                    right,
                ),
            ] {
                assert!(write_integer(&s, &mut bank, R, word));
                step(&s, &mut bank, unit_coords(), &inst).unwrap();
                assert_eq!(slot(&bank, R), Some(Slot::Integer(expected)));
            }
        }
    }

    #[test]
    fn masks_and_xor_read_old_words_before_overwriting() {
        let s = vectors();
        let mut bank = empty(2, 0, 0);
        let src = Reg32 { id: 0 };
        let reg = U32Operand::Reg { reg: R };
        assert!(write_integer(&s, &mut bank, src, 0xdead_beef));
        for (mask, expected) in [
            (0, 0),
            (u32::MAX, 0xdead_beef),
            (0x8000_0001, 0x8000_0001),
            (0x0f0f_f0f0, 0x0e0d_b0e0),
        ] {
            let inst = AndB32 {
                dst_r: R,
                src_r: src,
                mask,
            };
            step(&s, &mut bank, unit_coords(), &inst).unwrap();
            assert_eq!(read_r(&bank, reg), Some(expected));
        }
        for (lhs_r, rhs_u32, expected) in [
            (src, reg, 0xd0a0_0e0f),
            (R, U32Operand::Imm { val: 0xffff_ffff }, 0x2f5f_f1f0),
            (R, reg, 0),
        ] {
            let inst = XorB32 {
                dst_r: R,
                lhs_r,
                rhs_u32,
            };
            step(&s, &mut bank, unit_coords(), &inst).unwrap();
            assert_eq!(read_r(&bank, reg), Some(expected));
            assert_eq!(slot(&bank, src), Some(Slot::Integer(0xdead_beef)));
        }
    }

    #[test]
    fn missing_operands_are_not_zeros_or_unsupported_opcodes() {
        let s = vectors();
        let mut bank = empty(2, 0, 0);
        let undef = Reg32 { id: 0 };
        let one = U32Operand::Imm { val: 1 };
        step(
            &s,
            &mut bank,
            unit_coords(),
            &MovU32 {
                dst_r: R,
                src_u32: one,
            },
        )
        .unwrap();
        for inst in [
            AndB32 {
                dst_r: R,
                src_r: undef,
                mask: 0,
            },
            ShlB32 {
                dst_r: R,
                src_r: undef,
                shift: 33,
            },
            ShrU32 {
                dst_r: Reg32 { id: 2 },
                src_r: R,
                shift: 1,
            },
            XorB32 {
                dst_r: R,
                lhs_r: R,
                rhs_u32: U32Operand::Reg { reg: undef },
            },
            XorB32 {
                dst_r: R,
                lhs_r: Reg32 { id: 2 },
                rhs_u32: one,
            },
            AddU32 {
                dst_r: R,
                lhs_r: undef,
                rhs_u32: one,
            },
            SubU32 {
                dst_r: R,
                lhs_r: R,
                rhs_u32: U32Operand::Reg { reg: undef },
            },
            MulLoU32 {
                dst_r: R,
                lhs_r: R,
                rhs_u32: U32Operand::Reg {
                    reg: Reg32 { id: 2 },
                },
            },
            MadLoU32 {
                dst_r: R,
                a_r: R,
                b_u32: one,
                c_r: undef,
            },
        ] {
            assert_eq!(
                step(&s, &mut bank, unit_coords(), &inst),
                Err(Issue::Unresolved)
            );
            assert_eq!(read_r(&bank, U32Operand::Reg { reg: R }), Some(1));
        }
        let min = MinU32 {
            dst_r: R,
            lhs_r: R,
            rhs_r: R,
        };
        assert_eq!(
            step(&s, &mut bank, unit_coords(), &min),
            Err(Issue::Unsupported)
        );
    }

    #[test]
    fn foreign_parameters_and_registers_are_not_rebound() {
        let s = vectors();
        let mut bank = empty(1, 1, 0);
        assert_eq!(
            step(
                &s,
                &mut bank,
                unit_coords(),
                &LoadParamU64 {
                    dst_rd: TMP,
                    param_id: 2
                }
            ),
            Err(Issue::Unresolved)
        );
        assert_eq!(
            step(
                &s,
                &mut bank,
                unit_coords(),
                &LoadParamU64 {
                    dst_rd: BASE,
                    param_id: 0
                }
            ),
            Err(Issue::Unresolved)
        );
        assert_eq!(
            step(
                &s,
                &mut bank,
                unit_coords(),
                &MovU32 {
                    dst_r: Reg32 { id: 0 },
                    src_u32: U32Operand::Reg { reg: R }
                }
            ),
            Err(Issue::Unresolved)
        );
        assert_eq!(cell(&s, &bank, TMP, Storage::F32), None);
        assert_eq!(cell(&s, &bank, BASE, Storage::F32), None);
    }
}
