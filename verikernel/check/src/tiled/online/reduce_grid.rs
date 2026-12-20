//! Grid-level coordinate bijection, isolated-thread execution, conflict
//! freedom, and shape/view alignment lemmas shared by both `!static_abi_launch`
//! and `static_abi_launch` grid proofs.
use super::dot_match::*;
use super::err::*;
use super::loop_max::*;
use super::prologue_sym::*;
use super::reduce_conflict::*;
use super::reduce_helpers::*;
use super::single_pass_match::*;
use super::spec::*;
use super::spec_eval::*;
use super::spec_types::*;
use super::two_pass::*;
use crate::model_proofs::operational::core::*;
use crate::tiled::contraction_eval::*;
use verikernel_model::effects::element;
use verikernel_model::global_effects::*;
use verikernel_model::ideal::grid::*;
use verikernel_model::ideal::*;
use verikernel_model::interference::*;
use verikernel_model::ir::*;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::{general, *};
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::OpSpec;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

/// Read-only grid verification context bundling `(s, sp, p, l, env, inp, base,
/// mem, choices, b_prod)` across `reduce_grid`, `reduce_return*`, and
/// `reduce_return*_image`.
pub ghost struct OnlineGridCtx {
    pub s: OpSpec,
    pub sp: OnlineReduceSpec,
    pub p: KernelProgram,
    pub l: CoreLaunch,
    pub env: PrologueEnv,
    pub inp: InputState,
    pub base: ThreadContext,
    pub mem: Map<int, int>,
    pub choices: spec_fn(nat, nat) -> int,
    pub b_prod: nat,
}

impl OnlineGridCtx {
    pub(super) open spec fn lines(self) -> Seq<FlatPtxLine> {
        kernel_lines(&self.p)
    }

    pub(super) open spec fn init(self) -> ThreadState {
        spec_initial_state_for_program(&self.p, self.mem)
    }

    pub(super) open spec fn ctxs(self) -> Seq<ThreadContext> {
        general::grid_contexts(&self.l, &self.inp, self.base, self.choices)
    }

    pub(super) open spec fn view(self) -> ThreadMemView {
        build_view(&self.s, &self.sp, &self.inp, self.base, self.mem, self.b_prod)
    }

    pub(super) open spec fn traces(self, ns: Seq<nat>) -> Seq<Seq<MemoryEvent>> {
        isolated_traces(self.lines(), self.ctxs(), self.init(), ns)
    }

    pub(super) open spec fn flat(self, ns: Seq<nat>) -> Seq<MemoryEvent> {
        grid_events(self.traces(ns))
    }

    pub(super) open spec fn all_threads_ok(self, ns: Seq<nat>) -> bool {
        let lines = self.lines();
        let init = self.init();
        let ctxs = self.ctxs();
        let view = self.view();
        forall|t: int|
            0 <= t < ctxs.len() ==> {
                let (b, h, i, comp) = self.env.layout.thread_coords_tuple(view, ctxs[t]);
                let q_row = (b * (view.heads as int) + h) * (view.seq_len as int) + i;
                let kv_head = b * (view.kv_heads as int) + h / (view.per_group as int);
                thread_run_ok(
                    lines,
                    ctxs[t],
                    init,
                    view,
                    self.sp.mask,
                    self.sp.abs_tol,
                    q_row,
                    kv_head,
                    i,
                    comp,
                    #[trigger] ns[t],
                )
            }
    }
}

/// Completed isolated-grid execution outputs `(ns, after, words)` paired with
/// an `OnlineGridCtx`.
pub ghost struct OnlineGridResult {
    pub ns: Seq<nat>,
    pub after: Map<int, int>,
    pub words: Map<int, verimath_model::analysis::Cut>,
}

/// Either a matched single-pass tiled online kernel or a two-pass kernel.
pub enum OnlineProg {
    Single(SinglePassProg),
    Two(TwoPassProg),
}

impl OnlineProg {
    pub(super) open spec fn t_max(&self) -> u32 {
        match *self {
            OnlineProg::Single(ref sp) => sp.t_max,
            OnlineProg::Two(_) => 0,
        }
    }

    #[verifier::opaque]
    pub(super) open spec fn valid_for(
        &self,
        env: PrologueEnv,
        lines: Seq<FlatPtxLine>,
        mask: MaskKind,
        s_max: u32,
        seq_mult: u64,
        p: &KernelProgram,
    ) -> bool {
        match *self {
            OnlineProg::Single(ref sp) => {
                &&& sp.env == env
                &&& (s_max as int + sp.bc as int - 1) / (sp.bc as int) <= sp.t_max as int
                &&& sp.valid_in(
                    lines,
                    mask,
                    seq_mult,
                    p.reg_r_count as nat,
                    p.reg_rd_count as nat,
                    p.reg_f_count as nat,
                    p.reg_h_count as nat,
                    p.reg_p_count as nat,
                )
            },
            OnlineProg::Two(ref tp) => {
                &&& tp.env == env
                &&& tp.valid_in(
                    lines,
                    mask,
                    p.reg_r_count as nat,
                    p.reg_rd_count as nat,
                    p.reg_f_count as nat,
                    p.reg_h_count as nat,
                    p.reg_p_count as nat,
                )
            },
        }
    }
}

pub(super) open spec fn batch_prod_spec(sp: &OnlineReduceSpec, inp: &InputState) -> nat {
    size(eval_dims(sp.batch_dims@, inp))
}

pub(super) open spec fn layout_matches_launch(
    layout: GridLayout,
    sp: &OnlineReduceSpec,
    l: &CoreLaunch,
    inp: &InputState,
    b_prod: nat,
) -> bool {
    let seq_len = sp.seq_dim.eval(inp) as nat;
    &&& l.block[0] == 128 && l.block[1] == 1 && l.block[2] == 1
    &&& b_prod == batch_prod_spec(sp, inp) && b_prod > 0
    &&& match layout {
        GridLayout::Interleaved1D { h_bits } => {
            &&& h_bits <= 16
            &&& b_prod == 1
            &&& sp.heads as nat == pow2(h_bits as nat)
            &&& general::grid_extent_at(l, inp, 0) == (sp.heads as nat) * seq_len
            &&& general::grid_extent_at(l, inp, 1) == 1
            &&& general::grid_extent_at(l, inp, 2) == 1
        },
        GridLayout::Factored3D { swap_xy } => {
            &&& general::grid_extent_at(l, inp, 2) == b_prod
            &&& if swap_xy {
                general::grid_extent_at(l, inp, 0) == sp.heads as nat && general::grid_extent_at(
                    l,
                    inp,
                    1,
                ) == seq_len
            } else {
                general::grid_extent_at(l, inp, 0) == seq_len && general::grid_extent_at(l, inp, 1)
                    == sp.heads as nat
            }
        },
    }
}

pub(super) open spec fn build_view(
    s: &OpSpec,
    sp: &OnlineReduceSpec,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    b_prod: nat,
) -> ThreadMemView {
    let q_sh = buffer_shape(s, inp, sp.q_buf as int);
    let k_sh = buffer_shape(s, inp, sp.k_buf as int);
    let v_sh = buffer_shape(s, inp, sp.v_buf as int);
    ThreadMemView {
        q_base: base.params_u64[sp.q_buf] as int,
        k_base: base.params_u64[sp.k_buf] as int,
        v_base: base.params_u64[sp.v_buf] as int,
        out_base: base.params_u64[sp.out_buf] as int,
        q_buf: sp.q_buf,
        k_buf: sp.k_buf,
        v_buf: sp.v_buf,
        out_buf: sp.out_buf,
        q_bits: |idx: int| old_bits(inp, sp.q_buf as int, coord(q_sh, idx)),
        k_bits: |idx: int| old_bits(inp, sp.k_buf as int, coord(k_sh, idx)),
        v_bits: |idx: int| old_bits(inp, sp.v_buf as int, coord(v_sh, idx)),
        mem,
        batch_prod: b_prod,
        heads: sp.heads as nat,
        kv_heads: sp.kv_heads as nat,
        per_group: sp.per_group as nat,
        seq_len: sp.seq_dim.eval(inp) as nat,
        out_dtype: sp.out_dtype,
    }
}

pub(super) open spec fn tuple_to_thread(
    layout: GridLayout,
    view: ThreadMemView,
    b_flat: int,
    head: int,
    i: int,
    comp: int,
) -> nat {
    let h = view.heads as int;
    let s = view.seq_len as int;
    let cta = match layout {
        GridLayout::Interleaved1D { .. } => i * h + head,
        GridLayout::Factored3D { swap_xy } => {
            if swap_xy {
                (b_flat * s + i) * h + head
            } else {
                (b_flat * h + head) * s + i
            }
        },
    };
    (cta * 128 + comp) as nat
}

pub(super) proof fn lemma_shape_sizes_and_offset(
    s: &OpSpec,
    sp: &OnlineReduceSpec,
    inp: &InputState,
)
    requires
        sp.valid(s),
        input_valid(s, inp),
    ensures
        ({
            let b_prod = batch_prod_spec(sp, inp);
            let seq_len = sp.seq_dim.eval(inp) as nat;
            let q_sh = buffer_shape(s, inp, sp.q_buf as int);
            let k_sh = buffer_shape(s, inp, sp.k_buf as int);
            let v_sh = buffer_shape(s, inp, sp.v_buf as int);
            let o_sh = buffer_shape(s, inp, sp.out_buf as int);
            &&& b_prod > 0 && seq_len > 0
            &&& q_sh.len() >= 1 && positive(q_sh)
            &&& k_sh.len() >= 1 && positive(k_sh)
            &&& v_sh.len() >= 1 && positive(v_sh)
            &&& o_sh.len() >= 1 && positive(o_sh)
            &&& (sp.layout is Flat1D ==> q_sh.len() == 1 && k_sh.len() == 1 && v_sh.len() == 1
                && o_sh.len() == 1)
            &&& size(q_sh) == b_prod * (sp.heads as nat) * seq_len * 128
            &&& size(k_sh) == b_prod * (sp.kv_heads as nat) * seq_len * 128
            &&& size(v_sh) == b_prod * (sp.kv_heads as nat) * seq_len * 128
            &&& size(o_sh) == b_prod * (sp.heads as nat) * seq_len * 128
            &&& (forall|p: Shape| #[trigger]
                inside(o_sh, p) ==> {
                    let (b_flat, head, i, comp) = split_out_coord(sp, inp, p);
                    &&& 0 <= b_flat < b_prod as int
                    &&& 0 <= head < sp.heads as int
                    &&& 0 <= i < seq_len as int
                    &&& 0 <= comp < 128
                    &&& offset(o_sh, p) == ((b_flat * (sp.heads as int) + head) * (seq_len as int)
                        + i) * 128 + comp
                })
        }),
{
    reveal(OnlineReduceSpec::valid);
    let b_prod = batch_prod_spec(sp, inp);
    let seq_len = sp.seq_dim.eval(inp);
    let q_sh = buffer_shape(s, inp, sp.q_buf as int);
    let k_sh = buffer_shape(s, inp, sp.k_buf as int);
    let v_sh = buffer_shape(s, inp, sp.v_buf as int);
    let o_sh = buffer_shape(s, inp, sp.out_buf as int);
    match sp.layout {
        SpecLayout::Flat1D => {
            assert(eval_dims(sp.batch_dims@, inp) =~= Seq::<int>::empty());
            assert(b_prod == 1nat);
            let q_n = (sp.heads as int) * seq_len * 128;
            let kv_n = (sp.kv_heads as int) * seq_len * 128;
            assert(0 < kv_n <= q_n <= u64::MAX) by (nonlinear_arith)
                requires
                    sp.heads > 0 && sp.kv_heads > 0 && sp.per_group > 0,
                    sp.heads as int == (sp.kv_heads as int) * (sp.per_group as int),
                    seq_len > 0,
                    q_n == (sp.heads as int) * seq_len * 128,
                    kv_n == (sp.kv_heads as int) * seq_len * 128,
                    q_n <= u64::MAX,
            ;
            assert(q_sh =~= seq![q_n] && o_sh =~= seq![q_n]);
            assert(k_sh =~= seq![kv_n] && v_sh =~= seq![kv_n]);
            reveal_with_fuel(size, 2);
            assert(q_sh.skip(1) =~= Seq::<int>::empty() && o_sh.skip(1) =~= Seq::<int>::empty());
            assert(k_sh.skip(1) =~= Seq::<int>::empty() && v_sh.skip(1) =~= Seq::<int>::empty());
            assert(size(q_sh) == (q_n as nat) * 1nat && size(o_sh) == (q_n as nat) * 1nat);
            assert(size(k_sh) == (kv_n as nat) * 1nat && size(v_sh) == (kv_n as nat) * 1nat);
            assert((q_n as nat) * 1nat == q_n as nat && (kv_n as nat) * 1nat == kv_n as nat)
                by (nonlinear_arith);
            assert(q_n as nat == b_prod * (sp.heads as nat) * (seq_len as nat) * 128 && kv_n as nat
                == b_prod * (sp.kv_heads as nat) * (seq_len as nat) * 128) by (nonlinear_arith)
                requires
                    b_prod == 1nat,
                    sp.heads > 0 && sp.kv_heads > 0 && seq_len > 0,
                    q_n == (sp.heads as int) * seq_len * 128,
                    kv_n == (sp.kv_heads as int) * seq_len * 128,
            ;
            assert(size(q_sh) == b_prod * (sp.heads as nat) * (seq_len as nat) * 128);
            assert(size(o_sh) == b_prod * (sp.heads as nat) * (seq_len as nat) * 128);
            assert(size(k_sh) == b_prod * (sp.kv_heads as nat) * (seq_len as nat) * 128);
            assert(size(v_sh) == b_prod * (sp.kv_heads as nat) * (seq_len as nat) * 128);
            assert forall|p: Shape| #[trigger] inside(o_sh, p) implies {
                let (b_flat, head, i, comp) = split_out_coord(sp, inp, p);
                &&& 0 <= b_flat < 1 && 0 <= head < sp.heads as int && 0 <= i < seq_len && 0 <= comp
                    < 128
                &&& offset(o_sh, p) == ((b_flat * (sp.heads as int) + head) * seq_len + i) * 128
                    + comp
            } by {
                let idx = p[0];
                reveal_with_fuel(offset, 2);
                reveal_with_fuel(size, 2);
                assert(o_sh.skip(1) =~= Seq::<int>::empty() && p.skip(1) =~= Seq::<int>::empty());
                assert(size(o_sh.skip(1)) == 1 && offset(o_sh.skip(1), p.skip(1)) == 0);
                assert(offset(o_sh, p) == idx);
                let q_row = idx / 128;
                let comp = idx % 128;
                let head = q_row / seq_len;
                let i = q_row % seq_len;
                lemma_fundamental_div_mod(idx, 128);
                lemma_mod_bound(idx, 128);
                lemma_fundamental_div_mod(q_row, seq_len);
                lemma_mod_bound(q_row, seq_len);
                assert(0 <= q_row < (sp.heads as int) * seq_len && 0 <= head < sp.heads as int
                    && idx == ((0 * (sp.heads as int) + head) * seq_len + i) * 128 + comp)
                    by (nonlinear_arith)
                    requires
                        0 <= idx < (sp.heads as int) * seq_len * 128,
                        seq_len > 0,
                        sp.heads > 0,
                        idx == 128 * q_row + comp,
                        0 <= comp < 128,
                        q_row == seq_len * head + i,
                        0 <= i < seq_len,
                ;
            }
        },
        SpecLayout::MultiDim => {
            let r = sp.batch_dims@.len();
            let bsh = eval_dims(sp.batch_dims@, inp);
            assert(positive(bsh)) by {
                assert forall|j: int| 0 <= j < r implies bsh[j] > 0 by {
                    assert(sp.batch_dims@[j].min_val() > 0);
                }
            }
            lemma_size_positive(bsh);
            let q_exp = bsh.push(sp.heads as int).push(seq_len).push(128);
            let kv_exp = bsh.push(sp.kv_heads as int).push(seq_len).push(128);
            assert(q_sh =~= q_exp && o_sh =~= q_exp && k_sh =~= kv_exp && v_sh =~= kv_exp) by {
                assert forall|j: int| 0 <= j < r + 3 implies q_sh[j] == q_exp[j] && o_sh[j]
                    == q_exp[j] && k_sh[j] == kv_exp[j] && v_sh[j] == kv_exp[j] by {
                    if j < r {
                        assert(sp.batch_dims@[j].matches_extent(
                            s.domain.buffers@[sp.q_buf as int].shape@[j],
                        ));
                    }
                }
            }
            let q1 = bsh.push(sp.heads as int);
            let q2 = q1.push(seq_len);
            lemma_size_drop_last(q1);
            lemma_size_drop_last(q2);
            lemma_size_drop_last(q_exp);
            assert(q1.drop_last() =~= bsh && q2.drop_last() =~= q1 && q_exp.drop_last() =~= q2);
            let kv1 = bsh.push(sp.kv_heads as int);
            let kv2 = kv1.push(seq_len);
            lemma_size_drop_last(kv1);
            lemma_size_drop_last(kv2);
            lemma_size_drop_last(kv_exp);
            assert(kv1.drop_last() =~= bsh && kv2.drop_last() =~= kv1 && kv_exp.drop_last()
                =~= kv2);
            assert forall|p: Shape| #[trigger] inside(o_sh, p) implies {
                let (b_flat, head, i, comp) = split_out_coord(sp, inp, p);
                &&& 0 <= b_flat < b_prod as int && 0 <= head < sp.heads as int && 0 <= i < seq_len
                    && 0 <= comp < 128
                &&& offset(o_sh, p) == ((b_flat * (sp.heads as int) + head) * seq_len + i) * 128
                    + comp
            } by {
                let bc = p.subrange(0, r as int);
                let head = p[r as int];
                let i = p[(r + 1) as int];
                let comp = p[(r + 2) as int];
                assert(inside(bsh, bc));
                assert(bc.push(head).push(i).push(comp) =~= p);
                lemma_md_horner_flat(bsh, bc, sp.heads as int, seq_len, head, i, comp);
                if r > 0 {
                    lemma_horner_coord(bsh, bc);
                }
            }
        },
    }
}

pub(super) proof fn lemma_grid_layout_bijection(
    layout: GridLayout,
    sp: &OnlineReduceSpec,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    choices: spec_fn(nat, nat) -> int,
    view: ThreadMemView,
)
    requires
        sp.heads > 0 && sp.seq_dim.eval(inp) > 0,
        view.batch_prod == batch_prod_spec(sp, inp),
        view.heads == sp.heads as nat && view.seq_len == sp.seq_dim.eval(inp) as nat,
        view.batch_prod * view.heads * view.seq_len <= 16_777_216,
        layout_matches_launch(layout, sp, l, inp, view.batch_prod),
    ensures
        ({
            let ctxs = general::grid_contexts(l, inp, base, choices);
            &&& ctxs.len() == view.batch_prod * view.heads * view.seq_len * 128 > 0
            &&& (forall|t: int|
                0 <= t < ctxs.len() ==> {
                    let c = #[trigger] ctxs[t];
                    let (b, h, i, comp) = layout.thread_coords_tuple(view, c);
                    &&& layout.well_formed(view, c)
                    &&& 0 <= b < view.batch_prod as int && 0 <= h < view.heads as int && 0 <= i
                        < view.seq_len as int && 0 <= comp < 128
                    &&& tuple_to_thread(layout, view, b, h, i, comp) == t as nat
                })
            &&& (forall|b: int, h: int, i: int, comp: int|
                0 <= b < view.batch_prod as int && 0 <= h < view.heads as int && 0 <= i
                    < view.seq_len as int && 0 <= comp < 128 ==> {
                    let t = #[trigger] tuple_to_thread(layout, view, b, h, i, comp);
                    &&& t < ctxs.len()
                    &&& layout.thread_coords_tuple(view, ctxs[t as int]) == (b, h, i, comp)
                })
        }),
{
    let b_prod = view.batch_prod;
    let h_n = view.heads;
    let s_n = view.seq_len;
    let gx = general::grid_extent_at(l, inp, 0);
    let gy = general::grid_extent_at(l, inp, 1);
    let gz = general::grid_extent_at(l, inp, 2);
    let ctas = general::grid_ctas(l, inp);
    let n_t = general::grid_threads(l, inp);
    assert(general::block_threads(l) == 128nat);
    assert(ctas == b_prod * h_n * s_n && n_t == b_prod * h_n * s_n * 128 && n_t > 0 && gx
        <= 16_777_216 && gy <= 16_777_216 && gz <= 16_777_216) by (nonlinear_arith)
        requires
            ctas == gx * gy * gz,
            n_t == ctas * 128nat,
            b_prod > 0 && h_n > 0 && s_n > 0,
            b_prod * h_n * s_n <= 16_777_216,
            match layout {
                GridLayout::Interleaved1D { .. } => b_prod == 1 && gx == h_n * s_n && gy == 1 && gz
                    == 1,
                GridLayout::Factored3D { swap_xy } => gz == b_prod && (if swap_xy {
                    gx == h_n && gy == s_n
                } else {
                    gx == s_n && gy == h_n
                }),
            },
    ;
    let ctxs = general::grid_contexts(l, inp, base, choices);
    assert forall|t: int| 0 <= t < ctxs.len() implies {
        let c = #[trigger] ctxs[t];
        let (b, h, i, comp) = layout.thread_coords_tuple(view, c);
        &&& layout.well_formed(view, c)
        &&& 0 <= b < b_prod as int && 0 <= h < h_n as int && 0 <= i < s_n as int && 0 <= comp < 128
        &&& tuple_to_thread(layout, view, b, h, i, comp) == t as nat
    } by {
        let c = ctxs[t];
        let cta = (t as nat) / 128nat;
        let tid = (t as nat) % 128nat;
        lemma_fundamental_div_mod(t, 128);
        lemma_mod_bound(t, 128);
        lemma_small_mod(tid, 128);
        assert(cta < ctas) by (nonlinear_arith)
            requires
                0 <= t < ctas * 128,
                t == 128 * cta + tid,
                0 <= tid < 128,
        ;
        lemma_mod_bound(cta as int, gx as int);
        lemma_mod_bound((cta / gx) as int, gy as int);
        assert(gx * gy > 0) by (nonlinear_arith)
            requires
                gx > 0,
                gy > 0,
        ;
        lemma_fundamental_div_mod(cta as int, (gx * gy) as int);
        lemma_mod_bound(cta as int, (gx * gy) as int);
        assert(cta / (gx * gy) < gz) by (nonlinear_arith)
            requires
                cta < gx * gy * gz,
                gx > 0 && gy > 0 && gz > 0,
                cta == (gx * gy) * (cta / (gx * gy)) + cta % (gx * gy),
                0 <= cta % (gx * gy) < gx * gy,
        ;
        match layout {
            GridLayout::Interleaved1D { .. } => {
                lemma_small_mod(cta, gx);
                lemma_fundamental_div_mod(cta as int, h_n as int);
                lemma_mod_bound(cta as int, h_n as int);
                assert(0 <= (cta as int) / (h_n as int) < s_n as int && ((cta as int) / (
                h_n as int)) * (h_n as int) + (cta as int) % (h_n as int) == cta as int)
                    by (nonlinear_arith)
                    requires
                        0 <= cta < h_n * s_n,
                        h_n > 0,
                        cta == h_n * ((cta as int) / (h_n as int)) + (cta as int) % (h_n as int),
                        0 <= (cta as int) % (h_n as int) < h_n as int,
                ;
            },
            GridLayout::Factored3D { .. } => {
                lemma_fundamental_div_mod(cta as int, gx as int);
                lemma_fundamental_div_mod((cta / gx) as int, gy as int);
                lemma_div_denominator(cta as int, gx as int, gy as int);
                assert(((cta / (gx * gy)) * gy + (cta / gx) % gy) * gx + cta % gx == cta)
                    by (nonlinear_arith)
                    requires
                        gx > 0 && gy > 0,
                        cta == gx * (cta / gx) + cta % gx,
                        cta / gx == gy * ((cta / gx) / gy) + (cta / gx) % gy,
                        (cta / gx) / gy == cta / (gx * gy),
                ;
            },
        }
    }
    assert forall|b: int, h: int, i: int, comp: int|
        0 <= b < b_prod as int && 0 <= h < h_n as int && 0 <= i < s_n as int && 0 <= comp
            < 128 implies {
        let t = #[trigger] tuple_to_thread(layout, view, b, h, i, comp);
        t < ctxs.len() && layout.thread_coords_tuple(view, ctxs[t as int]) == (b, h, i, comp)
    } by {
        let cta = match layout {
            GridLayout::Interleaved1D { .. } => i * (h_n as int) + h,
            GridLayout::Factored3D { swap_xy } => if swap_xy {
                (b * (s_n as int) + i) * (h_n as int) + h
            } else {
                (b * (h_n as int) + h) * (s_n as int) + i
            },
        };
        assert(0 <= cta < ctas as int && 0 <= cta * 128 + comp < n_t as int) by (nonlinear_arith)
            requires
                0 <= b < b_prod as int && 0 <= h < h_n as int && 0 <= i < s_n as int && 0 <= comp
                    < 128,
                ctas == b_prod * h_n * s_n && n_t == ctas * 128,
                cta == match layout {
                    GridLayout::Interleaved1D { .. } => i * (h_n as int) + h,
                    GridLayout::Factored3D { swap_xy } => if swap_xy {
                        (b * (s_n as int) + i) * (h_n as int) + h
                    } else {
                        (b * (h_n as int) + h) * (s_n as int) + i
                    },
                },
                match layout {
                    GridLayout::Interleaved1D { .. } => b_prod == 1,
                    GridLayout::Factored3D { .. } => true,
                },
        ;
        lemma_fundamental_div_mod_converse(cta * 128 + comp, 128, cta, comp);
        match layout {
            GridLayout::Interleaved1D { .. } => {
                lemma_small_mod(cta as nat, gx);
                lemma_fundamental_div_mod_converse(cta, h_n as int, i, h);
            },
            GridLayout::Factored3D { swap_xy } => {
                if swap_xy {
                    assert(0 <= i * (h_n as int) + h < (h_n * s_n) as int && cta == b * ((h_n
                        * s_n) as int) + (i * (h_n as int) + h)) by (nonlinear_arith)
                        requires
                            0 <= b < b_prod as int && 0 <= h < h_n as int && 0 <= i < s_n as int,
                            cta == (b * (s_n as int) + i) * (h_n as int) + h,
                    ;
                    lemma_fundamental_div_mod_converse(cta, h_n as int, b * (s_n as int) + i, h);
                    lemma_fundamental_div_mod_converse(b * (s_n as int) + i, s_n as int, b, i);
                    lemma_fundamental_div_mod_converse(
                        cta,
                        (h_n * s_n) as int,
                        b,
                        i * (h_n as int) + h,
                    );
                } else {
                    assert(0 <= h * (s_n as int) + i < (s_n * h_n) as int && cta == b * ((s_n
                        * h_n) as int) + (h * (s_n as int) + i)) by (nonlinear_arith)
                        requires
                            0 <= b < b_prod as int && 0 <= h < h_n as int && 0 <= i < s_n as int,
                            cta == (b * (h_n as int) + h) * (s_n as int) + i,
                    ;
                    lemma_fundamental_div_mod_converse(cta, s_n as int, b * (h_n as int) + h, i);
                    lemma_fundamental_div_mod_converse(b * (h_n as int) + h, h_n as int, b, h);
                    lemma_fundamental_div_mod_converse(
                        cta,
                        (s_n * h_n) as int,
                        b,
                        h * (s_n as int) + i,
                    );
                }
            },
        }
    }
}

/// Run `lemma_exec_single_pass` or `lemma_exec_two_pass` across every thread in `ctxs`
/// and prove `isolated_returns`, `conflict_free`, and `defined_folds`.
pub(super) proof fn lemma_run_all_threads(gc: OnlineGridCtx, prog: &OnlineProg, s_max: u32) -> (ns:
    Seq<nat>)
    requires
        gc.sp.valid(&gc.s),
        input_valid(&gc.s, &gc.inp),
        spec_labels_unique(gc.lines()),
        0 < gc.sp.seq_dim.eval(&gc.inp) <= s_max as int <= 65536,
        real_dy(online_budget_dy(s_max, prog.t_max(), gc.sp.out_dtype)) <= real_dy(gc.sp.abs_tol),
        layout_matches_launch(gc.env.layout, &gc.sp, &gc.l, &gc.inp, gc.b_prod),
        prog.valid_for(gc.env, gc.lines(), gc.sp.mask, s_max, gc.sp.seq_dim.multiple(), &gc.p),
        ({
            let view = gc.view();
            let out_w = element::width(gc.sp.out_dtype) as int;
            let q_end = view.q_base + 2 * (view.q_elems() as int);
            let k_end = view.k_base + 2 * (view.kv_elems() as int);
            let v_end = view.v_base + 2 * (view.kv_elems() as int);
            let o_end = view.out_base + out_w * (view.q_elems() as int);
            &&& view.valid()
            &&& (q_end <= view.out_base || o_end <= view.q_base)
            &&& (k_end <= view.out_base || o_end <= view.k_base)
            &&& (v_end <= view.out_base || o_end <= view.v_base)
            &&& forall|t: int|
                0 <= t < gc.ctxs().len() ==> gc.env.matches_view(view, #[trigger] gc.ctxs()[t])
        }),
    ensures
        ({
            let lines = gc.lines();
            let init = gc.init();
            let ctxs = gc.ctxs();
            let traces = gc.traces(ns);
            &&& ctxs.len() == gc.b_prod * (gc.sp.heads as nat) * (gc.sp.seq_dim.eval(
                &gc.inp,
            ) as nat) * 128 > 0
            &&& ns.len() == ctxs.len()
            &&& isolated_returns(lines, ctxs, init, ns)
            &&& conflict_free(traces)
            &&& defined_folds(lines, ctxs, init, ns)
            &&& gc.all_threads_ok(ns)
        }),
{
    hide(PrologueEnv::matches_view);
    let s = &gc.s;
    let sp = &gc.sp;
    let p = &gc.p;
    let l = &gc.l;
    let env = gc.env;
    let inp = &gc.inp;
    let base = gc.base;
    let mem = gc.mem;
    let choices = gc.choices;
    let b_prod = gc.b_prod;
    let lines = gc.lines();
    let init = gc.init();
    let ctxs = gc.ctxs();
    let view = gc.view();
    lemma_spec_basic_facts(s, sp, inp);
    assert(spec_mem_well_formed(mem) && view.batch_prod * view.heads * view.seq_len <= 16_777_216)
        by {
        reveal(ThreadMemView::valid);
    }
    lemma_initial_state_well_formed(p, mem);
    lemma_grid_layout_bijection(env.layout, sp, l, inp, base, choices, view);

    let ns = Seq::new(
        ctxs.len(),
        |t: int|
            {
                let (b, h, i, comp) = env.layout.thread_coords_tuple(view, ctxs[t]);
                let q_row = (b * (view.heads as int) + h) * (view.seq_len as int) + i;
                let kv_head = b * (view.kv_heads as int) + h / (view.per_group as int);
                choose|n: nat| #[trigger]
                    thread_run_ok(
                        lines,
                        ctxs[t],
                        init,
                        view,
                        sp.mask,
                        sp.abs_tol,
                        q_row,
                        kv_head,
                        i,
                        comp,
                        n,
                    )
            },
    );
    assert forall|t: int| 0 <= t < ctxs.len() implies {
        let (b, h, i, comp) = env.layout.thread_coords_tuple(view, ctxs[t]);
        let q_row = (b * (view.heads as int) + h) * (view.seq_len as int) + i;
        let kv_head = b * (view.kv_heads as int) + h / (view.per_group as int);
        thread_run_ok(
            lines,
            ctxs[t],
            init,
            view,
            sp.mask,
            sp.abs_tol,
            q_row,
            kv_head,
            i,
            comp,
            #[trigger] ns[t],
        )
    } by {
        lemma_run_one_thread(
            lines,
            ctxs[t],
            init,
            view,
            prog,
            env,
            p,
            sp.mask,
            s_max,
            sp.seq_dim.multiple(),
            sp.abs_tol,
        );
    }
    assert(isolated_returns(lines, ctxs, init, ns)) by {
        assert forall|t: nat| t < ctxs.len() implies spec_trace_ends(
            lines,
            ctxs[t as int],
            init,
            #[trigger] ns[t as int],
            StepOutcome::Terminated(
                spec_trace_state_after(lines, ctxs[t as int], init, ns[t as int]),
            ),
        ) by {
            let (b, h, i, comp) = env.layout.thread_coords_tuple(view, ctxs[t as int]);
            let q_row = (b * (view.heads as int) + h) * (view.seq_len as int) + i;
            let kv_head = b * (view.kv_heads as int) + h / (view.per_group as int);
            lemma_thread_run_outcome(
                lines,
                ctxs[t as int],
                init,
                view,
                sp.mask,
                sp.abs_tol,
                q_row,
                kv_head,
                i,
                comp,
                ns[t as int],
            );
        }
        assert forall|t: int| 0 <= t < ctxs.len() implies (#[trigger] ctxs[t]).params_u32
            == ctxs[0].params_u32 && ctxs[t].params_u64 == ctxs[0].params_u64 by {};
    }
    assert(defined_folds(lines, ctxs, init, ns)) by {
        assert forall|t: int| 0 <= t < ctxs.len() implies #[trigger] ideal_after(
            lines,
            ctxs[t],
            init,
            ns[t],
        ) is Some by {
            let (b, h, i, comp) = env.layout.thread_coords_tuple(view, ctxs[t]);
            let q_row = (b * (view.heads as int) + h) * (view.seq_len as int) + i;
            let kv_head = b * (view.kv_heads as int) + h / (view.per_group as int);
            lemma_thread_run_outcome(
                lines,
                ctxs[t],
                init,
                view,
                sp.mask,
                sp.abs_tol,
                q_row,
                kv_head,
                i,
                comp,
                ns[t],
            );
        }
    }
    lemma_traces_conflict_free(s, sp, p, l, env, inp, base, mem, choices, b_prod, ns);
    ns
}

} // verus!
