//! One integer register bank for an entire scalar grid. Only displacements are
//! affine; an ABI pointer retains its identity until the actual thread is known.
use super::coordinate::Index;
use super::*;
use crate::scalar::float::symbolic::SymCell;
use verikernel_model::geometry::*;

verus! {

#[derive(Copy, Clone)]
struct Address {
    base: Option<u32>,
    offset: Index,
}

pub struct Bank {
    r: Vec<Option<Index>>,
    rd: Vec<Option<Address>>,
}

impl Address {
    spec fn eval(&self, ctx: ThreadContext) -> int {
        let base = match self.base {
            None => 0int,
            Some(b) => ctx.params_u64[b] as int,
        };
        base + self.offset.eval(ctx.coords)
    }

    spec fn fits(&self, s: &OpSpec, c: ThreadCoords) -> bool {
        let n = self.offset.eval(c);
        match self.base {
            None => 0 <= n < 18446744073709551616,
            Some(b) => {
                &&& b < s.domain.buffers@.len()
                &&& (buffer_dtype_at(s, b as int) == Storage::F32 || buffer_dtype_at(s, b as int)
                    == Storage::Bf16)
                &&& 0 <= n < span(s, b)
            },
        }
    }
}

/// Only live integer values matter. Predicate, floating and memory state can
/// change independently between two integer instructions.
pub closed spec fn represented(
    s: &OpSpec,
    bank: &Bank,
    ctx: ThreadContext,
    pre: ThreadState,
) -> bool {
    &&& bank.r@.len() == pre.r.len()
    &&& bank.rd@.len() == pre.rd.len()
    &&& forall|i: int|
        0 <= i < bank.r@.len() ==> match #[trigger] bank.r@[i] {
            None => true,
            Some(x) => 0 <= x.eval(ctx.coords) < 4294967296 && pre.r[i] == Some(x.eval(ctx.coords)),
        }
    &&& forall|i: int|
        0 <= i < bank.rd@.len() ==> match #[trigger] bank.rd@[i] {
            None => true,
            Some(w) => w.fits(s, ctx.coords) && pre.rd[i] == Some(w.eval(ctx)),
        }
}

pub closed spec fn r_len(bank: &Bank) -> nat {
    bank.r@.len()
}

pub closed spec fn rd_len(bank: &Bank) -> nat {
    bank.rd@.len()
}

pub fn rd_count(bank: &Bank) -> (n: usize)
    ensures
        n == rd_len(bank),
{
    bank.rd.len()
}

pub proof fn lemma_lengths(s: &OpSpec, bank: &Bank, ctx: ThreadContext, pre: ThreadState)
    requires
        represented(s, bank, ctx, pre),
    ensures
        pre.r.len() == r_len(bank),
        pre.rd.len() == rd_len(bank),
{
}

pub proof fn lemma_resolved_sym_dtype(
    s: &OpSpec,
    l: &CoreLaunch,
    bank: &Bank,
    reg: Reg64,
    d: Storage,
    cell: SymCell,
)
    requires
        resolved_sym(s, l, bank, reg, d, cell),
    ensures
        buffer_dtype_at(s, cell.buffer as int) == d,
{
}

pub closed spec fn blank(bank: &Bank, r: u32, rd: u32) -> bool {
    &&& bank.r@.len() == r
    &&& bank.rd@.len() == rd
    &&& forall|i: int| 0 <= i < r ==> #[trigger] bank.r@[i] == None
    &&& forall|i: int| 0 <= i < rd ==> #[trigger] bank.rd@[i] == None
}

/// Allocate after replay checks the program's register budget.
pub fn empty(r: u32, rd: u32) -> (bank: Bank)
    ensures
        blank(&bank, r, rd),
{
    Bank { r: slots(r), rd: slots(rd) }
}

pub proof fn lemma_empty(
    s: &OpSpec,
    bank: &Bank,
    ctx: ThreadContext,
    pre: ThreadState,
    r: u32,
    rd: u32,
)
    requires
        static_vectors(s),
        blank(bank, r, rd),
        pre.r == spec_uninit_ints(r),
        pre.rd == spec_uninit_ints(rd),
    ensures
        represented(s, bank, ctx, pre),
{
}

pub proof fn lemma_frame(
    s: &OpSpec,
    bank: &Bank,
    ctx: ThreadContext,
    pre: ThreadState,
    post: ThreadState,
)
    requires
        represented(s, bank, ctx, pre),
        pre.r == post.r,
        pre.rd == post.rd,
    ensures
        represented(s, bank, ctx, post),
{
}

fn register(bank: &Bank, reg: Reg32) -> (out: Option<Index>)
    ensures
        out is Some ==> reg.id < bank.r@.len() && bank.r@[reg.id as int] == out,
{
    if (reg.id as usize) < bank.r.len() {
        bank.r[reg.id as usize]
    } else {
        None
    }
}

fn operand(bank: &Bank, op: U32Operand) -> (out: Option<Index>)
    ensures
        out is Some ==> match op {
            U32Operand::Imm { val } => forall|c: ThreadCoords| #[trigger]
                (out->Some_0).eval(c) == val,
            U32Operand::Reg { reg } => reg.id < bank.r@.len() && bank.r@[reg.id as int] == out,
        },
{
    match op {
        U32Operand::Imm { val } => Some(Index::constant(val)),
        U32Operand::Reg { reg } => register(bank, reg),
    }
}

fn address(bank: &Bank, reg: Reg64) -> (out: Option<Address>)
    ensures
        out is Some ==> reg.id < bank.rd@.len() && bank.rd@[reg.id as int] == out,
{
    if (reg.id as usize) < bank.rd.len() {
        bank.rd[reg.id as usize]
    } else {
        None
    }
}

/// A register holding a constant can supply either factor. Two varying
/// factors would need a nonlinear representation.
fn product(a: Index, b: Index) -> (out: Option<Index>)
    ensures
        out is Some ==> forall|c: ThreadCoords| #[trigger]
            (out->Some_0).eval(c) == a.eval(c) * b.eval(c),
{
    if b.cta == 0 && b.tid == 0 && b.bias <= u32::MAX as u64 {
        let x = a.scale(b.bias as u32)?;
        assert forall|c: ThreadCoords| #[trigger] x.eval(c) == a.eval(c) * b.eval(c) by {
            vstd::arithmetic::mul::lemma_mul_basics(c.cta_x as int);
            vstd::arithmetic::mul::lemma_mul_basics(c.tid_x as int);
        }
        Some(x)
    } else if a.cta == 0 && a.tid == 0 && a.bias <= u32::MAX as u64 {
        let x = b.scale(a.bias as u32)?;
        assert forall|c: ThreadCoords| #[trigger] x.eval(c) == a.eval(c) * b.eval(c) by {
            vstd::arithmetic::mul::lemma_mul_is_commutative(a.eval(c), b.eval(c));
        }
        Some(x)
    } else {
        None
    }
}

/// Compute against the old bank. The caller proves the unwrapped value fits
/// for every thread before committing even an in-place write.
fn narrow(bank: &Bank, inst: &KernelInst) -> (out: Option<(Reg32, Index)>)
    ensures
        out is Some ==> {
            let (dst, x) = out->Some_0;
            &&& (*inst is ReadSpecial || *inst is MovU32 || *inst is AddU32 || *inst is MulLoU32
                || *inst is MadLoU32)
            &&& forall|v: IdealValues, pre: ThreadState| #[trigger]
                ideal_transfer(*inst, pre, v) == Some(v)
            &&& forall|s: &OpSpec, ctx: ThreadContext, pre: ThreadState| #[trigger]
                represented(s, bank, ctx, pre) ==> {
                    let n = x.eval(ctx.coords);
                    spec_wrap32(n) == n ==> spec_exec_inst(*inst, ctx, pre) == spec_commit_r(
                        pre,
                        dst,
                        Ok(n),
                    )
                }
        },
{
    let pair = match inst {
        KernelInst::ReadSpecial { dst_r, reg } => (*dst_r, Index::special(*reg)?),
        KernelInst::MovU32 { dst_r, src_u32 } => (*dst_r, operand(bank, *src_u32)?),
        KernelInst::AddU32 { dst_r, lhs_r, rhs_u32 } => {
            let a = register(bank, *lhs_r)?;
            (*dst_r, a.add(&operand(bank, *rhs_u32)?)?)
        },
        KernelInst::MulLoU32 { dst_r, lhs_r, rhs_u32 } => {
            (*dst_r, product(register(bank, *lhs_r)?, operand(bank, *rhs_u32)?)?)
        },
        KernelInst::MadLoU32 { dst_r, a_r, b_u32, c_r } => {
            let ab = product(register(bank, *a_r)?, operand(bank, *b_u32)?)?;
            (*dst_r, ab.add(&register(bank, *c_r)?)?)
        },
        _ => return None,
    };
    Some(pair)
}

fn wide_result(s: &OpSpec, bank: &Bank, inst: &KernelInst) -> (out: Option<(Reg64, Address)>)
    ensures
        out is Some ==> {
            let (dst, w) = out->Some_0;
            &&& (*inst is LoadParamU64 || *inst is CvtU64U32 || *inst is MulWideU32
                || *inst is AddU64 || *inst is AddU64Imm)
            &&& forall|v: IdealValues, pre: ThreadState| #[trigger]
                ideal_transfer(*inst, pre, v) == Some(v)
            &&& forall|ctx: ThreadContext, pre: ThreadState| #[trigger]
                represented(s, bank, ctx, pre) && bases(s, ctx) ==> {
                    let n = w.eval(ctx);
                    spec_wrap64(n) == n ==> spec_exec_inst(*inst, ctx, pre) == spec_commit_rd(
                        pre,
                        dst,
                        Ok(n),
                    )
                }
        },
{
    let ghost mut mul_rhs: Option<(Index, u32)> = None;
    let (dst, base, offset) = match inst {
        KernelInst::LoadParamU64 { dst_rd, param_id } => {
            if *param_id as usize >= s.domain.buffers.len() {
                return None;
            }
            (*dst_rd, Some(*param_id), Index::constant(0))
        },
        KernelInst::CvtU64U32 { dst_rd, src_r } => (*dst_rd, None, register(bank, *src_r)?),
        KernelInst::MulWideU32 { dst_rd, lhs_r, rhs_u32 } => {
            let rhs_idx = operand(bank, *rhs_u32)?;
            let k = rhs_idx.constant_value()?;
            let lhs_idx = register(bank, *lhs_r)?;
            let prod = lhs_idx.scale(k)?;
            proof {
                mul_rhs = Some((rhs_idx, k));
            }
            (*dst_rd, None, prod)
        },
        KernelInst::AddU64 { dst_rd, lhs_rd, rhs_rd } => {
            let a = address(bank, *lhs_rd)?;
            let b = address(bank, *rhs_rd)?;
            let id = match (a.base, b.base) {
                (Some(id), None) | (None, Some(id)) => Some(id),
                (None, None) => None,
                (Some(_), Some(_)) => return None,
            };
            (*dst_rd, id, a.offset.add(&b.offset)?)
        },
        KernelInst::AddU64Imm { dst_rd, lhs_rd, imm64 } => {
            let a = address(bank, *lhs_rd)?;
            let c = Index::constant_u64(*imm64);
            let off = a.offset.add(&c)?;
            (*dst_rd, a.base, off)
        },
        _ => return None,
    };
    let w = Address { base, offset };
    proof {
        assert forall|ctx: ThreadContext, pre: ThreadState| #[trigger]
            represented(s, bank, ctx, pre) && bases(s, ctx) implies {
            let n = w.eval(ctx);
            spec_wrap64(n) == n ==> spec_exec_inst(*inst, ctx, pre) == spec_commit_rd(
                pre,
                dst,
                Ok(n),
            )
        } by {
            match *inst {
                KernelInst::MulWideU32 { lhs_r, rhs_u32, .. } => {
                    let (rhs_idx, k) = mul_rhs->Some_0;
                    assert(rhs_idx.eval(ctx.coords) == k as int);
                },
                KernelInst::AddU64Imm { lhs_rd, imm64, .. } => {
                    let a = bank.rd@[lhs_rd.id as int]->Some_0;
                    assert(w.eval(ctx) == a.eval(ctx) + imm64 as int);
                },
                _ => {},
            }
        }
    }
    Some((dst, w))
}

spec fn active(l: &CoreLaunch, c: ThreadCoords) -> bool {
    exists|t: nat| t < grid_threads(l) && #[trigger] thread_coords(l, t) == c
}

fn within(l: &CoreLaunch, x: &Index, limit: u64) -> (ok: bool)
    ensures
        ok && grid_geometry(l) ==> forall|c: ThreadCoords|
            active(l, c) ==> 0 <= #[trigger] x.eval(c) < limit,
{
    let ok = x.within(l, limit);
    assert forall|c: ThreadCoords| ok && grid_geometry(l) && active(l, c) implies 0
        <= #[trigger] x.eval(c) < limit by {
        let t = choose|t: nat| t < grid_threads(l) && #[trigger] thread_coords(l, t) == c;
        assert(0 <= x.eval(thread_coords(l, t)) < limit);
    }
    ok
}

/// Check the full byte displacement before adding any unknown base. A wide
/// integer is at most the product of two u32 values, strictly below u64::MAX.
fn bounded(s: &OpSpec, l: &CoreLaunch, w: &Address) -> (ok: bool)
    ensures
        ok && static_vectors(s) && grid_geometry(l) ==> forall|c: ThreadCoords|
            active(l, c) ==> #[trigger] w.fits(s, c),
{
    let Some(b) = w.base else { return within(l, &w.offset, u64::MAX) };
    if b as usize >= s.domain.buffers.len() {
        return false;
    }
    let decl = &s.domain.buffers[b as usize];
    let elem_bytes: u64 = match decl.dtype {
        Storage::F32 => 4,
        Storage::Bf16 => 2,
        _ => return false,
    };
    if decl.shape.len() != 1 {
        return false;
    }
    let Extent::Const { val } = decl.shape[0] else { return false };
    val <= 4294967296 && within(l, &w.offset, elem_bytes * val)
}

pub closed spec fn transfer(
    s: &OpSpec,
    l: &CoreLaunch,
    before: &Bank,
    after: &Bank,
    inst: KernelInst,
) -> bool {
    &&& !(inst is LdGlobalF32 || inst is StGlobalF32 || inst is LdGlobalBf16ToF32
        || inst is StGlobalF32AsBf16)
    &&& forall|v: IdealValues, pre: ThreadState| #[trigger] ideal_transfer(inst, pre, v) == Some(v)
    &&& forall|ctx: ThreadContext, pre: ThreadState| #[trigger]
        represented(s, before, ctx, pre) && bases(s, ctx) && active(l, ctx.coords) ==> {
            let result = spec_exec_inst(inst, ctx, pre);
            &&& result is Ok
            &&& represented(s, after, ctx, result->Ok_0)
            &&& result->Ok_0 == (ThreadState { r: result->Ok_0.r, rd: result->Ok_0.rd, ..pre })
        }
}

pub fn step(s: &OpSpec, l: &CoreLaunch, bank: &mut Bank, inst: &KernelInst) -> (ok: bool)
    ensures
        ok && static_vectors(s) && grid_geometry(l) ==> transfer(
            s,
            l,
            old(bank),
            final(bank),
            *inst,
        ),
        !ok ==> *final(bank) == *old(bank),
{
    hide(spec_exec_inst);
    hide(ideal_transfer);
    hide(active);
    hide(grid_geometry);
    hide(static_vectors);
    if let Some((dst, x)) = narrow(bank, inst) {
        if dst.id as usize >= bank.r.len() || !within(l, &x, 4294967296) {
            return false;
        }
        proof {
            assert forall|c: ThreadCoords| grid_geometry(l) && active(l, c) implies spec_wrap32(
                #[trigger] x.eval(c),
            ) == x.eval(c) by {
                vstd::arithmetic::div_mod::lemma_small_mod(x.eval(c) as nat, 4294967296);
            }
        }
        bank.r.set(dst.id as usize, Some(x));
    } else {
        let Some((dst, w)) = wide_result(s, bank, inst) else { return false };
        if dst.id as usize >= bank.rd.len() || !bounded(s, l, &w) {
            return false;
        }
        proof {
            assert forall|ctx: ThreadContext|
                static_vectors(s) && grid_geometry(l) && active(l, ctx.coords) && #[trigger] bases(
                    s,
                    ctx,
                ) implies w.fits(s, ctx.coords) && spec_wrap64(w.eval(ctx)) == w.eval(ctx) by {
                assert(w.fits(s, ctx.coords));
                if let Some(b) = w.base {
                    assert(ctx.params_u64[b] as int + span(s, b) <= 18446744073709551616);
                }
                assert(0 <= w.eval(ctx) < 18446744073709551616);
                vstd::arithmetic::div_mod::lemma_small_mod(
                    w.eval(ctx) as nat,
                    18446744073709551616,
                );
            }
        }
        bank.rd.set(dst.id as usize, Some(w));
    }
    true
}

pub proof fn lemma_next(
    s: &OpSpec,
    l: &CoreLaunch,
    before: &Bank,
    after: &Bank,
    inst: KernelInst,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    pre: ThreadState,
    v: IdealValues,
    lines: Seq<FlatPtxLine>,
    index: nat,
    t: nat,
)
    requires
        static_vectors(s),
        grid_geometry(l),
        t < grid_threads(l),
        ctx.coords == thread_coords(l, t),
        element::ownership::binding(s, inp, l.params@, ctx, mem),
        represented(s, before, ctx, pre),
        transfer(s, l, before, after, inst),
        pre.pc < lines.len(),
        lines[pre.pc as int] == (FlatPtxLine::Inst { inst }),
    ensures
        spec_step(lines, ctx, pre) is Next,
        spec_step_mem_event(lines, ctx, pre, index) == None,
        ideal_step(lines, ctx, pre, v) == Some(v),
        ({
            let post = spec_step(lines, ctx, pre)->Next_0;
            &&& represented(s, after, ctx, post)
            &&& post.pc == pre.pc + 1
            &&& post.scalar_ordinal == pre.scalar_ordinal
            &&& post.f == pre.f && post.h == pre.h && post.mem == pre.mem
            &&& post.p == pre.p
        }),
{
    hide(input_valid);
    hide(spec_exec_inst);
    hide(ideal_transfer);
    assert forall|b: u32| b < s.domain.buffers@.len() implies {
        &&& ctx.params_u64.dom().contains(b)
        &&& (#[trigger] ctx.params_u64[b]) as int + span(s, b) <= 18446744073709551616
    } by {
        lemma_vector_shape(s, inp, b as int);
        assert(binding::interval(s, inp, ctx, b));
        assert(element::end(s, inp, ctx, b) == ctx.params_u64[b] as int + span(s, b));
    }
    assert(bases(s, ctx));
    assert(active(l, ctx.coords));
    let empty = ThreadState { mem: Map::empty(), ..pre };
    assert(represented(s, before, ctx, empty));
    lemma_no_word_access(inst, ctx, empty);
    lemma_frame(
        s,
        after,
        ctx,
        spec_exec_inst(inst, ctx, pre)->Ok_0,
        spec_step(lines, ctx, pre)->Next_0,
    );
}

pub closed spec fn resolved(s: &OpSpec, l: &CoreLaunch, bank: &Bank, reg: Reg64, b: u32) -> bool {
    &&& reg.id < bank.rd@.len()
    &&& b < s.domain.buffers@.len()
    &&& buffer_dtype_at(s, b as int) == Storage::F32
    &&& match bank.rd@[reg.id as int] {
        None => false,
        Some(w) => {
            &&& w.base == Some(b)
            &&& forall|t: nat|
                t < grid_threads(l) ==> {
                    let c = #[trigger] thread_coords(l, t);
                    &&& w.fits(s, c)
                    &&& w.offset.eval(c) == t * 4
                }
        },
    }
}

/// An in-bounds address is not enough: the full grid must follow the
/// identity mapping, including the first thread of every subsequent CTA.
pub fn buffer(s: &OpSpec, l: &CoreLaunch, bank: &Bank, reg: Reg64) -> (res: Option<u32>)
    ensures
        static_vectors(s) && grid_geometry(l) && res is Some ==> resolved(
            s,
            l,
            bank,
            reg,
            res->Some_0,
        ),
{
    let w = address(bank, reg)?;
    let b = w.base?;
    if b as usize >= s.domain.buffers.len()
        || !matches!(s.domain.buffers[b as usize].dtype, Storage::F32) {
        return None;
    }
    if !w.offset.linear(l, 4) || !bounded(s, l, &w) {
        return None;
    }
    assert forall|t: nat| t < grid_threads(l) implies active(
        l,
        #[trigger] thread_coords(l, t),
    ) by {}
    Some(b)
}

/// Resolution of a 64-bit register to an affine F32 or BF16 cell `buf[scale * t + bias]`.
pub closed spec fn resolved_sym(
    s: &OpSpec,
    l: &CoreLaunch,
    bank: &Bank,
    reg: Reg64,
    d: Storage,
    cell: SymCell,
) -> bool {
    &&& (d == Storage::F32 || d == Storage::Bf16)
    &&& reg.id < bank.rd@.len()
    &&& cell.buffer < s.domain.buffers@.len()
    &&& buffer_dtype_at(s, cell.buffer as int) == d
    &&& match bank.rd@[reg.id as int] {
        None => false,
        Some(w) => {
            &&& w.base == Some(cell.buffer)
            &&& forall|t: nat|
                t < grid_threads(l) ==> {
                    let c = #[trigger] thread_coords(l, t);
                    let idx = cell.scale as int * t as int + cell.bias as int;
                    &&& w.fits(s, c)
                    &&& 0 <= idx < vector_len(s, cell.buffer as int)
                    &&& idx <= u32::MAX
                    &&& w.offset.eval(c) == idx * element::width(d)
                }
        },
    }
}

/// Resolve a 64-bit pointer register to a thread-affine F32 or BF16 `SymCell`.
pub fn resolve_sym(s: &OpSpec, l: &CoreLaunch, bank: &Bank, reg: Reg64, d: Storage) -> (res: Option<
    SymCell,
>)
    ensures
        static_vectors(s) && grid_geometry(l) && res is Some ==> resolved_sym(
            s,
            l,
            bank,
            reg,
            d,
            res->Some_0,
        ),
{
    let elem_bytes: u64 = match d {
        Storage::F32 => 4,
        Storage::Bf16 => 2,
        _ => return None,
    };
    let w = address(bank, reg)?;
    let b = w.base?;
    if b as usize >= s.domain.buffers.len() {
        return None;
    }
    let decl = &s.domain.buffers[b as usize];
    let same_dtype =
        matches!((d, decl.dtype), (Storage::F32, Storage::F32) | (Storage::Bf16, Storage::Bf16));
    if !same_dtype || decl.shape.len() != 1 {
        return None;
    }
    let Extent::Const { val: len } = decl.shape[0] else { return None };
    if !bounded(s, l, &w) {
        return None;
    }
    let (scale, bias) = w.offset.affine_elements(l, elem_bytes, len)?;
    let out = SymCell { buffer: b, scale, bias };
    proof {
        if static_vectors(s) && grid_geometry(l) {
            assert(vector_buffer(&s.domain.buffers@[b as int]));
            assert(vector_len(s, b as int) == len);
            assert(element::width(d) == elem_bytes as int) by {
                match d {
                    Storage::F32 | Storage::Bf16 => {},
                    _ => {},
                }
            }
            assert forall|t: nat| t < grid_threads(l) implies {
                let c = #[trigger] thread_coords(l, t);
                let idx = out.scale as int * t as int + out.bias as int;
                &&& w.fits(s, c)
                &&& 0 <= idx < vector_len(s, out.buffer as int)
                &&& idx <= u32::MAX
                &&& w.offset.eval(c) == idx * element::width(d)
            } by {
                assert(active(l, thread_coords(l, t)));
                vstd::arithmetic::mul::lemma_mul_inequality(0, t as int, scale as int);
                vstd::arithmetic::mul::lemma_mul_inequality(
                    t as int,
                    grid_threads(l) - 1,
                    scale as int,
                );
                vstd::arithmetic::mul::lemma_mul_is_commutative(t as int, scale as int);
                vstd::arithmetic::mul::lemma_mul_is_commutative(grid_threads(l) - 1, scale as int);
            }
            assert(resolved_sym(s, l, bank, reg, d, out));
        }
    }
    Some(out)
}

pub proof fn lemma_sym_cell(
    s: &OpSpec,
    l: &CoreLaunch,
    bank: &Bank,
    ctx: ThreadContext,
    pre: ThreadState,
    reg: Reg64,
    d: Storage,
    cell: SymCell,
    t: u32,
)
    requires
        resolved_sym(s, l, bank, reg, d, cell),
        static_vectors(s),
        grid_geometry(l),
        (t as nat) < grid_threads(l),
        ctx.coords == thread_coords(l, t as nat),
        represented(s, bank, ctx, pre),
    ensures
        cell.buffer < s.domain.buffers@.len(),
        cell.at(t).index < vector_len(s, cell.buffer as int),
        buffer_dtype_at(s, cell.buffer as int) == d,
        spec_current_rd(pre, reg) == Ok(
            element::at(s, ctx, cell.buffer, seq![cell.at(t).index as int]),
        ),
{
    let w = bank.rd@[reg.id as int]->Some_0;
    assert(w.fits(s, ctx.coords));
    let idx = cell.scale as int * t as int + cell.bias as int;
    assert(0 <= idx <= u32::MAX);
    assert(cell.at(t).index as int == idx);
    assert(w.offset.eval(ctx.coords) == idx * element::width(d));
    assert(vector_buffer(&s.domain.buffers@[cell.buffer as int]));
}

/// Resolution of a 32-bit register to a thread-uniform constant.
pub closed spec fn resolved_const_u32(bank: &Bank, reg: Reg32, val: u32) -> bool {
    &&& reg.id < bank.r@.len()
    &&& match bank.r@[reg.id as int] {
        Some(x) => forall|c: ThreadCoords| #[trigger] x.eval(c) == val as int,
        None => false,
    }
}

pub fn const_u32(bank: &Bank, reg: Reg32) -> (out: Option<u32>)
    ensures
        out is Some ==> resolved_const_u32(bank, reg, out->Some_0),
{
    register(bank, reg)?.constant_value()
}

pub closed spec fn r_updated_const(before: &Bank, after: &Bank, reg: Reg32, val: u32) -> bool {
    &&& reg.id < before.r@.len()
    &&& after.rd@ == before.rd@
    &&& after.r@ == before.r@.update(
        reg.id as int,
        Some(Index { cta: 0, tid: 0, bias: val as u64 }),
    )
}

pub closed spec fn rd_cleared(before: &Bank, after: &Bank, reg: Reg64) -> bool {
    &&& reg.id < before.rd@.len()
    &&& after.r@ == before.r@
    &&& after.rd@ == before.rd@.update(reg.id as int, None)
}

pub fn set_const_u32(bank: &mut Bank, reg: Reg32, val: u32) -> (ok: bool)
    ensures
        ok ==> r_updated_const(old(bank), final(bank), reg, val),
        ok ==> resolved_const_u32(final(bank), reg, val),
        !ok ==> *final(bank) == *old(bank),
{
    if reg.id as usize >= bank.r.len() {
        return false;
    }
    let c = Index { cta: 0, tid: 0, bias: val as u64 };
    proof {
        assert forall|coords: ThreadCoords| #[trigger] c.eval(coords) == val as int by {
            vstd::arithmetic::mul::lemma_mul_basics(coords.cta_x as int);
            vstd::arithmetic::mul::lemma_mul_basics(coords.tid_x as int);
        }
    }
    bank.r.set(reg.id as usize, Some(c));
    true
}

pub fn clear_rd(bank: &mut Bank, reg: Reg64) -> (ok: bool)
    ensures
        ok ==> rd_cleared(old(bank), final(bank), reg),
        !ok ==> *final(bank) == *old(bank),
{
    if reg.id as usize >= bank.rd.len() {
        return false;
    }
    bank.rd.set(reg.id as usize, None);
    true
}

pub proof fn lemma_const_u32(
    s: &OpSpec,
    bank: &Bank,
    ctx: ThreadContext,
    pre: ThreadState,
    reg: Reg32,
    val: u32,
)
    requires
        represented(s, bank, ctx, pre),
        resolved_const_u32(bank, reg, val),
    ensures
        reg.id < pre.r.len(),
        pre.r[reg.id as int] == Some(val as int),
{
}

pub proof fn lemma_set_const_u32_state(
    s: &OpSpec,
    before: &Bank,
    after: &Bank,
    ctx: ThreadContext,
    pre: ThreadState,
    post: ThreadState,
    reg: Reg32,
    val: u32,
)
    requires
        represented(s, before, ctx, pre),
        r_updated_const(before, after, reg, val),
        post.r == pre.r.update(reg.id as int, Some(val as int)),
        post.rd == pre.rd,
    ensures
        represented(s, after, ctx, post),
{
}

pub proof fn lemma_clear_rd_state(
    s: &OpSpec,
    before: &Bank,
    after: &Bank,
    ctx: ThreadContext,
    pre: ThreadState,
    post: ThreadState,
    reg: Reg64,
)
    requires
        represented(s, before, ctx, pre),
        rd_cleared(before, after, reg),
        post.r == pre.r,
        post.rd.len() == pre.rd.len(),
        forall|i: int| 0 <= i < pre.rd.len() && i != reg.id as int ==> post.rd[i] == pre.rd[i],
    ensures
        represented(s, after, ctx, post),
{
}

pub proof fn lemma_cell(
    s: &OpSpec,
    l: &CoreLaunch,
    bank: &Bank,
    ctx: ThreadContext,
    pre: ThreadState,
    reg: Reg64,
    b: u32,
    t: nat,
)
    requires
        resolved(s, l, bank, reg, b),
        static_vectors(s),
        grid_geometry(l),
        t < grid_threads(l),
        ctx.coords == thread_coords(l, t),
        represented(s, bank, ctx, pre),
    ensures
        b < s.domain.buffers@.len(),
        t <= u32::MAX,
        t < vector_len(s, b as int),
        buffer_dtype_at(s, b as int) == Storage::F32,
        spec_current_rd(pre, reg) == Ok(element::at(s, ctx, b, seq![t as int])),
{
    let w = bank.rd@[reg.id as int]->Some_0;
    assert(w.fits(s, ctx.coords));
    assert(w.offset.eval(ctx.coords) == 4 * t);
    assert(vector_buffer(&s.domain.buffers@[b as int]));
}

// The second CTA starts at 33, not 32. A shorter stride is in range, yet
// can never resolve, even if the supplied allocation has spare capacity.
proof fn example_collision(s: &OpSpec, l: &CoreLaunch, bank: &Bank, b: u32)
    requires
        bank.rd@.len() > 0,
        bank.rd@[0] == Some(Address { base: Some(b), offset: Index { cta: 128, tid: 4, bias: 0 } }),
{
    let one = verikernel_model::launch::DimExpr::Const { val: 1 };
    let grid = CoreLaunch {
        grid: [verikernel_model::launch::DimExpr::Const { val: 2 }, one, one],
        block: [33, 1, 1],
        ..*l
    };
    assert(grid_geometry(&grid) && grid_threads(&grid) == 66);
    let c = thread_coords(&grid, 33);
    assert(c.cta_x == 1 && c.tid_x == 0);
    assert(bank.rd@[0]->Some_0.offset.eval(c) == 128);
    assert(!resolved(s, &grid, bank, Reg64 { id: 0 }, b));
}

// In-place arithmetic must see the old addend, but never a value from
// before an overwrite. The model wraps a low word; this projection cannot.
proof fn example_alias(ctx: ThreadContext, pre: ThreadState) {
    let a = Reg32 { id: 0 };
    let c = Reg32 { id: 1 };
    let mad = KernelInst::MadLoU32 { dst_r: c, a_r: a, b_u32: U32Operand::Imm { val: 33 }, c_r: c };
    let tail = ThreadState { r: seq![Some(1int), Some(32int)], ..pre };
    assert(spec_exec_inst(mad, ctx, tail) == Ok(spec_set_r(tail, 1, 65)));
    let changed = spec_set_r(tail, 1, 0);
    assert(spec_exec_inst(mad, ctx, changed) == Ok(spec_set_r(changed, 1, 33)));
    let missing = ThreadState { r: seq![Some(1int), None], ..pre };
    assert(spec_exec_inst(mad, ctx, missing) is Err);
    let large = spec_set_r(tail, 1, 4294967295);
    assert(spec_exec_inst(mad, ctx, large) == Ok(spec_set_r(large, 1, 32)));
    assert(spec_wrap32(4294967295int + 33) != 4294967295 + 33);
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use verikernel_model::ir::{
        KernelInst::*,
        U32Operand::{Imm, Reg},
    };
    use verikernel_model::launch::{CoreParamKind, DimExpr, TargetArch};
    use verimath_model::opspec::{Access, BufferDecl, Domain, Effects, Math, Mode, Numerics};

    const CTA: Reg32 = Reg32 { id: 5 };
    const TID: Reg32 = Reg32 { id: 2 };
    const X: Reg64 = Reg64 { id: 3 };
    const Y: Reg64 = Reg64 { id: 1 };
    const OFFSET: Reg64 = Reg64 { id: 0 };

    fn vectors(n: u64) -> (OpSpec, CoreLaunch) {
        let s = OpSpec {
            domain: Domain {
                dims: vec![],
                scalars: vec![],
                constraints: vec![],
                buffers: (0..2)
                    .map(|_| BufferDecl {
                        dtype: Storage::F32,
                        shape: vec![Extent::Const { val: n }],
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
        };
        let l = CoreLaunch {
            entry_name: b"k".to_vec(),
            target_arch: TargetArch::Sm90a,
            grid: [2, 1, 1].map(|val| DimExpr::Const { val }),
            block: [33, 1, 1],
            static_smem_bytes: 0,
            dynamic_smem_bytes: 0,
            max_smem_limit: 0,
            maxnreg: None,
            params: (0..2)
                .map(|param_id| CoreParamDecl {
                    param_id,
                    name: format!("p{param_id}").into_bytes(),
                    kind: CoreParamKind::Ptr { buf_id: param_id },
                })
                .collect(),
            tensor_maps: vec![],
            shared_regions: vec![],
        };
        (s, l)
    }

    fn grid_address(s: &OpSpec, l: &CoreLaunch, stride: u32) -> Bank {
        let mut bank = empty(6, 4);
        for inst in [
            ReadSpecial {
                dst_r: TID,
                reg: SpecialReg::TidX,
            },
            LoadParamU64 {
                dst_rd: Y,
                param_id: 1,
            },
            ReadSpecial {
                dst_r: CTA,
                reg: SpecialReg::CtaIdX,
            },
            MadLoU32 {
                dst_r: TID,
                a_r: CTA,
                b_u32: Imm { val: stride },
                c_r: TID,
            },
            MulWideU32 {
                dst_rd: OFFSET,
                lhs_r: TID,
                rhs_u32: Imm { val: 4 },
            },
            LoadParamU64 {
                dst_rd: X,
                param_id: 0,
            },
        ] {
            assert!(step(s, l, &mut bank, &inst), "{inst:?}");
        }
        bank
    }

    #[test]
    fn partial_warp_in_place_addresses_must_cover_both_ctas() {
        let (s, l) = vectors(66);
        let src = AddU64 {
            dst_rd: X,
            lhs_rd: X,
            rhs_rd: OFFSET,
        };
        let dst = AddU64 {
            dst_rd: Y,
            lhs_rd: OFFSET,
            rhs_rd: Y,
        };
        for stride in [32, 33, 34] {
            let mut bank = grid_address(&s, &l, stride);
            assert_eq!(step(&s, &l, &mut bank, &src), stride <= 33);
            assert_eq!(step(&s, &l, &mut bank, &dst), stride <= 33);
            assert_eq!(buffer(&s, &l, &bank, X), (stride == 33).then_some(0));
            assert_eq!(buffer(&s, &l, &bank, Y), (stride == 33).then_some(1));
        }
        let (short, _) = vectors(65);
        let mut bank = grid_address(&short, &l, 33);
        assert!(!step(&short, &l, &mut bank, &src));
    }

    #[test]
    fn separate_products_and_moves_follow_the_current_definition() {
        let (s, l) = vectors(66);
        let mut bank = empty(6, 4);
        let stride = Reg32 { id: 4 };
        let tmp = Reg32 { id: 0 };
        for inst in [
            MovU32 {
                dst_r: stride,
                src_u32: Imm { val: 33 },
            },
            ReadSpecial {
                dst_r: CTA,
                reg: SpecialReg::CtaIdX,
            },
            MulLoU32 {
                dst_r: CTA,
                lhs_r: stride,
                rhs_u32: Reg { reg: CTA },
            },
            MovU32 {
                dst_r: tmp,
                src_u32: Reg { reg: CTA },
            },
            MovU32 {
                dst_r: CTA,
                src_u32: Imm { val: 0 },
            },
            ReadSpecial {
                dst_r: TID,
                reg: SpecialReg::TidX,
            },
            AddU32 {
                dst_r: TID,
                lhs_r: tmp,
                rhs_u32: Reg { reg: TID },
            },
            MulLoU32 {
                dst_r: TID,
                lhs_r: TID,
                rhs_u32: Imm { val: 4 },
            },
            CvtU64U32 {
                dst_rd: OFFSET,
                src_r: TID,
            },
            LoadParamU64 {
                dst_rd: Y,
                param_id: 1,
            },
            AddU64 {
                dst_rd: OFFSET,
                lhs_rd: Y,
                rhs_rd: OFFSET,
            },
        ] {
            assert!(step(&s, &l, &mut bank, &inst), "{inst:?}");
        }
        assert_eq!(buffer(&s, &l, &bank, OFFSET), Some(1));
        assert!(!step(
            &s,
            &l,
            &mut bank,
            &AddU64 {
                dst_rd: Y,
                lhs_rd: OFFSET,
                rhs_rd: Y
            }
        ));
        assert!(step(
            &s,
            &l,
            &mut bank,
            &CvtU64U32 {
                dst_rd: OFFSET,
                src_r: CTA
            }
        ));
        assert_eq!(buffer(&s, &l, &bank, OFFSET), None);
        assert!(step(
            &s,
            &l,
            &mut bank,
            &AddU64 {
                dst_rd: Y,
                lhs_rd: Y,
                rhs_rd: OFFSET
            }
        ));
        assert_eq!(buffer(&s, &l, &bank, Y), None);
    }

    #[test]
    fn last_lane_checks_width_even_without_a_memory_use() {
        let (s, l) = vectors(66);
        let mut bank = empty(6, 4);
        let add = |val| AddU32 {
            dst_r: TID,
            lhs_r: TID,
            rhs_u32: Imm { val },
        };
        let k = Imm { val: u32::MAX };
        for inst in [
            ReadSpecial {
                dst_r: TID,
                reg: SpecialReg::TidX,
            },
            add(u32::MAX - 32),
            ReadSpecial {
                dst_r: CTA,
                reg: SpecialReg::CtaIdX,
            },
            MulWideU32 {
                dst_rd: OFFSET,
                lhs_r: TID,
                rhs_u32: k,
            },
        ] {
            assert!(step(&s, &l, &mut bank, &inst), "{inst:?}");
        }
        for inst in [
            add(1),
            MulLoU32 {
                dst_r: TID,
                lhs_r: TID,
                rhs_u32: Imm { val: 2 },
            },
            MadLoU32 {
                dst_r: CTA,
                a_r: CTA,
                b_u32: k,
                c_r: TID,
            },
        ] {
            assert!(!step(&s, &l, &mut bank, &inst), "{inst:?}");
        }
        assert!(step(
            &s,
            &l,
            &mut bank,
            &LoadParamU64 {
                dst_rd: X,
                param_id: 0
            }
        ));
        assert!(!step(
            &s,
            &l,
            &mut bank,
            &AddU64 {
                dst_rd: X,
                lhs_rd: X,
                rhs_rd: OFFSET
            }
        ));
    }

    #[test]
    fn reject_undefined_foreign_and_unsupported_writes_without_losing_the_old_value() {
        let (s, l) = vectors(66);
        let mut bank = grid_address(&s, &l, 33);
        assert!(step(
            &s,
            &l,
            &mut bank,
            &AddU64 {
                dst_rd: X,
                lhs_rd: X,
                rhs_rd: OFFSET
            }
        ));
        let missing = Reg32 { id: 1 };
        for inst in [
            MovU32 {
                dst_r: TID,
                src_u32: Reg { reg: missing },
            },
            MadLoU32 {
                dst_r: TID,
                a_r: CTA,
                b_u32: Imm { val: 0 },
                c_r: missing,
            },
            CvtU64U32 {
                dst_rd: X,
                src_r: Reg32 { id: 6 },
            },
            AddU64 {
                dst_rd: X,
                lhs_rd: X,
                rhs_rd: Reg64 { id: 2 },
            },
            LoadParamU64 {
                dst_rd: X,
                param_id: 2,
            },
            LoadParamU64 {
                dst_rd: Reg64 { id: 4 },
                param_id: 0,
            },
            ReadSpecial {
                dst_r: Reg32 { id: 6 },
                reg: SpecialReg::TidX,
            },
            ReadSpecial {
                dst_r: TID,
                reg: SpecialReg::LaneId,
            },
            AddU64Imm {
                dst_rd: X,
                lhs_rd: X,
                imm64: 4,
            },
        ] {
            assert!(!step(&s, &l, &mut bank, &inst), "{inst:?}");
        }
        assert_eq!(buffer(&s, &l, &bank, X), Some(0));
    }
}
