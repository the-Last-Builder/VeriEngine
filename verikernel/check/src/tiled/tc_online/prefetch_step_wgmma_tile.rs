//! Descriptor and input-element facts for either operand of a shared-memory issue.
use super::prefetch_inv::*;
use super::prefetch_layout::*;
use super::prefetch_plan_body::*;
use super::prefetch_ring::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_wgmma_input::*;
use super::prefetch_sym::*;
use super::prefetch_sym_file::*;
use super::prefetch_tiles::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::*;
use verimath_model::analysis::*;
use verimath_model::number::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// One shared-memory operand tile for a warpgroup issue.
pub ghost struct PfWgTile {
    pub x: PfWg,
    pub ks: int,
    pub b: bool,
}

impl PfWgTile {
    pub(super) open spec fn valid(self) -> bool {
        self.x.input() && self.x.issue(self.ks)
    }

    pub(super) open spec fn slot(self) -> nat {
        self.x.g.ring.cons_k % (self.x.se.rc.lay.stages as nat)
    }

    pub(super) open spec fn rows(self) -> int {
        if self.b {
            self.x.se.rc.lay.tile_n as int
        } else {
            64int
        }
    }

    pub(super) open spec fn base(self) -> int {
        let rc = self.x.se.rc;
        if self.b {
            pf_slot_b(&rc.l, rc.place, rc.lay, self.slot())
        } else {
            pf_slot_a(&rc.l, rc.place, rc.lay, self.slot())
        }
    }

    pub(super) open spec fn reg(self) -> Reg64 {
        let d = self.x.desc(self.ks);
        if self.b {
            d.desc_b
        } else {
            d.desc_a
        }
    }

    pub(super) open spec fn word(self) -> int {
        encode_general_wgmma_desc(self.base() + 32 * self.ks, 16, 1024, SwizzleKind::Xor128B)
    }

    pub(super) open spec fn row(self, r: int, k: int) -> Option<int> {
        let rc = self.x.se.rc;
        general_wgmma_row(&rc.l, rc.place, self.word(), self.rows(), r, k)
    }

    pub(super) open spec fn addr(self, r: int, k: int) -> int {
        let rc = self.x.se.rc;
        general_wgmma_half_addr(&rc.l, rc.place, self.word(), self.rows(), r, k)
    }

    pub(super) open spec fn bits(self, r: int, k: int) -> int {
        let rc = self.x.se.rc;
        let i = if self.b {
            rc.ctx0.coords.cta_x as int
        } else {
            rc.ctx0.coords.cta_y as int
        };
        let buf = if self.b {
            rc.lay.rhs_buf
        } else {
            rc.lay.lhs_buf
        };
        tensor_bits(
            &rc.inp,
            buf as int,
            seq![i * self.rows() + r, 64 * (self.x.g.ring.cons_k as int) + 16 * self.ks + k],
        )
    }

    #[verifier::opaque]
    pub(super) open spec fn half(self, r: int, k: int) -> bool {
        let pre = self.x.pre;
        let a = self.addr(r, k);
        let bits = self.bits(r, k);
        let cs = self.x.plan.cs;
        &&& smem_halves(pre.smem).dom().contains(a)
        &&& smem_halves(pre.smem)[a] as int == bits
        &&& smem_ideal_typed(Storage::Bf16, pre.smem_ideal, a) == Some(
            Cut::point(Storage::Bf16.decode(bits)),
        )
        &&& Storage::Bf16.finite(bits)
        &&& abs(Storage::Bf16.decode(bits)) <= real_dy(
            if self.b {
                cs.bound_rhs
            } else {
                cs.bound_lhs
            },
        )
    }
}

pub(super) proof fn lemma_descriptor(q: PfWgTile)
    requires
        q.valid(),
    ensures
        spec_current_rd(q.x.pre.threads[0], q.reg()) == Ok(q.word()),
        forall|t: int|
            0 <= t < 128 ==> #[trigger] spec_current_rd(
                q.x.pre.threads.subrange(0, 128)[t],
                q.reg(),
            ) == Ok(q.word()),
{
    let x = q.x;
    let rc = x.se.rc;
    let lay = rc.lay;
    let sym = x.plan.sym_at@[x.pc() as int];
    let reg = q.reg();
    let off = if q.b {
        lay.b_off
    } else {
        0u32
    };
    let v = PfSymU64::GmmaDesc {
        region: lay.arena_region,
        slot_kind: 1,
        stride: lay.slot_stride,
        off,
        sub_off: (32 * q.ks) as u32,
    };
    assert(reg.id < sym.rd@.len() && sym.rd@[reg.id as int] == v) by {
        reveal(pf_compute_valid);
        assert(x.plan.flavor->WgmmaTmaEpi_issue_pcs@[q.ks] == x.pc());
    }
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, lay);
    let wg = x.pre.threads.subrange(0, 128);
    assert forall|t: int| 0 <= t < 128 implies #[trigger] spec_current_rd(wg[t], reg) == Ok(
        q.word(),
    ) by {
        lemma_pf_sym_extract(x.se, &x.plan, x.g, x.pre, t);
        let ec = pf_eval_ctx(rc, x.g, t);
        let ac = PfAgreeCtx { l: rc.l, place: rc.place, ctx: x.se.contexts[t], ec };
        let iv = IdealValues { regs: x.pre.ideal_regs[t], words: x.pre.global_ideal };
        assert(wg[t] == x.pre.threads[t] && wg[t].pc == x.pc() && ec.iter == x.g.ring.cons_k);
        assert(pf_eval_u64(&rc.l, rc.place, ac.ctx, ec, v) == Some(q.word()));
        lemma_pf_agrees_rd(&sym, ac, wg[t], iv, reg);
    }
    assert(wg[0] == x.pre.threads[0]);
}

proof fn lemma_input_bound(q: PfWgTile, r: int, k: int)
    requires
        q.valid(),
        descriptor::coordinate(q.rows(), r, k),
    ensures
        Storage::Bf16.finite(q.bits(r, k)),
        abs(Storage::Bf16.decode(q.bits(r, k))) <= real_dy(
            if q.b {
                q.x.plan.cs.bound_rhs
            } else {
                q.x.plan.cs.bound_lhs
            },
        ),
{
    let rc = q.x.se.rc;
    let lay = rc.lay;
    let cs = rc.cs;
    let i = if q.b {
        rc.ctx0.coords.cta_x as int
    } else {
        rc.ctx0.coords.cta_y as int
    };
    let rows = q.rows();
    let dim = if q.b {
        lay.n_val as int
    } else {
        lay.m_val as int
    };
    reveal(PrefetchLayout::valid);
    assert(i * rows + rows <= dim) by (nonlinear_arith)
        requires
            0 <= i < dim / rows,
            rows > 0,
            dim % rows == 0,
    ;
    let pos = seq![i * rows + r, 64 * (q.x.g.ring.cons_k as int) + 16 * q.ks + k];
    assert(inside(seq![dim, lay.k_val as int], pos));
    assert(input_valid(&rc.s, &rc.inp)) by {
        reveal(binding);
    }
    assert(eval_dims(cs.batch_dims@, &rc.inp) =~= Seq::<int>::empty());
    let buf = if q.b {
        lay.rhs_buf
    } else {
        lay.lhs_buf
    };
    assert(q.bits(r, k) == tensor_bits(&rc.inp, buf as int, pos));
}

proof fn lemma_tile_loaded(q: PfWgTile)
    requires
        q.valid(),
    ensures
        ({
            let rc = q.x.se.rc;
            let ck = q.x.g.ring.cons_k;
            &&& pf_tile_a_loaded(&rc.s, &rc.l, &rc.inp, rc.place, rc.ctx0, rc.lay, ck, q.x.pre)
            &&& pf_tile_b_loaded(&rc.s, &rc.l, &rc.inp, rc.place, rc.ctx0, rc.lay, ck, q.x.pre)
        }),
{
    let rs = q.x.g.ring;
    let stages = q.x.se.rc.lay.stages as nat;
    lemma_fundamental_div_mod(rs.cons_k as int, stages as int);
    assert(rs.slots[q.slot() as int].lap * stages + q.slot() == rs.cons_k) by (nonlinear_arith)
        requires
            rs.slots[q.slot() as int].lap == rs.cons_k / stages,
            rs.cons_k == stages * (rs.cons_k / stages) + q.slot(),
    ;
    reveal(pf_ring_slots_tiles);
}

proof fn lemma_tile_addr(q: PfWgTile, r: int, k: int)
    requires
        q.valid(),
        descriptor::coordinate(q.rows(), r, k),
    ensures
        q.addr(r, k) == tma_swizzle_addr(
            q.base() + (r * 64 + 16 * q.ks + k) * 2,
            SwizzleKind::Xor128B,
        ),
        q.row(r, k) is Some,
        q.base() <= q.row(r, k)->Some_0 && q.row(r, k)->Some_0 + 16 <= q.base() + q.rows() * 128,
        q.addr(r, k) == q.row(r, k)->Some_0 + 2 * (k % 8),
        q.row(r, k) == q.row(r, 8 * (k / 8)),
{
    hide(tma_swizzle_addr);
    hide(general_wgmma_row);
    let rc = q.x.se.rc;
    let lay = rc.lay;
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, lay);
    assert(lay.a_bytes == 64 * 128 && lay.b_bytes == 128 * lay.tile_n) by {
        reveal(PrefetchLayout::valid);
    }
    let ar = placement::general_binding(&rc.l, rc.place, lay.arena_region)->Some_0;
    let base = q.base();
    let rows = q.rows();
    let desc = encode_general_wgmma_desc(base + 32 * q.ks, 16, 1024, SwizzleKind::Xor128B);
    assert(q.row(r, k) == general_wgmma_row(&rc.l, rc.place, desc, rows, r, k));
    lemma_pf_wgmma_half_addr(&rc.l, rc.place, lay, base, rows, (q.ks, r, k));
    lemma_general_wgmma_row_swizzled(
        &rc.l,
        rc.place,
        lay.arena_region,
        ar,
        base,
        32 * q.ks,
        SwizzleKind::Xor128B,
        rows,
        r,
        k,
    );
    lemma_general_wgmma_row_swizzled(
        &rc.l,
        rc.place,
        lay.arena_region,
        ar,
        base,
        32 * q.ks,
        SwizzleKind::Xor128B,
        rows,
        r,
        8 * (k / 8),
    );
    assert(q.addr(r, k) == tma_swizzle_addr(
        base + (r * 64 + (16 * q.ks + k)) * 2,
        SwizzleKind::Xor128B,
    ));
}

pub(super) proof fn lemma_tile_half(q: PfWgTile, r: int, k: int)
    requires
        q.valid(),
        descriptor::coordinate(q.rows(), r, k),
    ensures
        q.half(r, k),
        q.row(r, k) is Some,
        q.base() <= q.row(r, k)->Some_0 && q.row(r, k)->Some_0 + 16 <= q.base() + q.rows() * 128,
        q.addr(r, k) == q.row(r, k)->Some_0 + 2 * (k % 8),
        q.row(r, k) == q.row(r, 8 * (k / 8)),
{
    hide(smem_ideal_typed);
    hide(smem_halves);
    hide(tma_swizzle_addr);
    lemma_tile_addr(q, r, k);
    lemma_input_bound(q, r, k);
    lemma_tile_loaded(q);
    let pre = q.x.pre;
    let a = q.addr(r, k);
    assert(a == tma_swizzle_addr(q.base() + (r * 64 + 16 * q.ks + k) * 2, SwizzleKind::Xor128B));
    reveal(PfWgTile::half);
    let rc = q.x.se.rc;
    let j = 16 * q.ks + k;
    let si = q.slot();
    assert(0 <= j < 64);
    assert(smem_halves(pre.smem).dom().contains(a) && smem_halves(pre.smem)[a] as int == q.bits(
        r,
        k,
    ) && smem_ideal_typed(Storage::Bf16, pre.smem_ideal, a) == Some(
        Cut::point(Storage::Bf16.decode(q.bits(r, k))),
    )) by {
        if q.b {
            reveal(pf_tile_b_loaded);
            assert(tma_swizzle_addr(
                pf_slot_b(&rc.l, rc.place, rc.lay, si) + (r * 64 + j) * 2,
                SwizzleKind::Xor128B,
            ) == a);
            assert(smem_halves(pre.smem).dom().contains(a));
        } else {
            reveal(pf_tile_a_loaded);
            assert(tma_swizzle_addr(
                pf_slot_a(&rc.l, rc.place, rc.lay, si) + (r * 64 + j) * 2,
                SwizzleKind::Xor128B,
            ) == a);
            assert(smem_halves(pre.smem).dom().contains(a));
        }
    }
}

} // verus!
