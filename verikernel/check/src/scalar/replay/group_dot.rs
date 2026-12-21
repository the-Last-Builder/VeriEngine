//! Numerical staging only. The caller binds these four old warps and the
//! gathered rows to the issuing group, descriptors and physical read image.
//! Nothing here establishes participation, visibility or completion.
use super::banks::Warp;
use crate::profile::target_supports_wgmma;
use crate::scalar::{float::*, registers, tensor, tensor::warpgroup::Fragments};
use verikernel_format::emit;
use verikernel_model::fragments::warpgroup as layout;
use verikernel_model::ir::*;
use verikernel_model::launch::TargetArch;
use verimath_check::numerics::affine::Cell;
use verimath_model::analysis::Cut;
use verimath_model::opspec::value::*;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

pub(super) mod bound;

verus! {

pub(super) open spec fn shape(
    arch: TargetArch,
    f: &Fragments,
    warps: &[Warp],
    a: &[[Float; 8]],
    b: &[[Float; 8]],
) -> bool {
    &&& arch == TargetArch::Sm90a
    &&& spec_wgmma_bf16_width(f.width())
    &&& warps.len() == 4
    &&& forall|w: int|
        0 <= w < 4 ==> (#[trigger] warps[w]).lanes@.len() == 32 && warps[w].pairs@.len() == 32
            && exists|bank: &[Vec<Option<[Float; 2]>>]| #[trigger] bank@ == warps[w].pairs@
    &&& match f.sources() {
        Some(regs) => regs.len() == 4 && a.len() == 0,
        None => a.len() == 128,
    }
    &&& b.len() == 2 * f.width()
}

pub(super) open spec fn zero(c: Float) -> bool {
    &&& real_dy(c.error) == 0real
    &&& forall|at: spec_fn(Cell) -> real| #[trigger] models(c, at, 0, Some(Cut::point(0real)))
}

pub(super) open spec fn shared_line(rows: &[[Float; 8]], line: int, x: Seq<Float>) -> bool {
    &&& 0 <= line && 2 * line + 1 < rows.len()
    &&& x.len() == 16
    &&& forall|k: int| 0 <= k < 16 ==> #[trigger] x[k] == rows[2 * line + k / 8][k % 8]
}

pub(super) open spec fn register_at(
    warps: &[Warp],
    regs: Seq<Reg32>,
    row: int,
    k: int,
    x: Float,
) -> bool {
    let (t, slot, half) = layout::a_slot(row, k);
    let bank = warps[t / 32].pairs@[t % 32]@;
    let id = regs[slot].id as int;
    &&& 0 <= t < 128 && t / 32 == row / 16
    &&& 0 <= slot < regs.len() && 0 <= half < 2
    &&& id < bank.len() && bank[id] is Some
    &&& (bank[id]->Some_0)[half] == x
}

/// Each witness is constrained at every k, including the actual packed half
/// and register ID in RS. Only the unscaled case can ignore the old D value.
pub(super) open spec fn cell(
    arch: TargetArch,
    f: &Fragments,
    warps: &[Warp],
    a: &[[Float; 8]],
    b: &[[Float; 8]],
    thread: int,
    slot: int,
    value: Float,
) -> bool {
    let (row, col) = layout::d_coord(thread, slot);
    let bank = warps[thread / 32].lanes@[thread % 32].bank@;
    let id = f.destinations()[slot].id as int;
    &&& 0 <= thread < 128 && 0 <= slot < f.destinations().len()
    &&& 0 <= row < 64 && 0 <= col < f.width()
    &&& id < bank.len()
    &&& exists|x: Seq<Float>, y: Seq<Float>, c: Float|
        {
            &&& #[trigger] tensor::dot_correct(arch, x, y, c, value)
            &&& if f.accumulates() {
                bank[id] == Some(c)
            } else {
                zero(c)
            }
            &&& match f.sources() {
                Some(regs) => forall|k: int|
                    0 <= k < 16 ==> register_at(warps, regs, row, k, #[trigger] x[k]),
                None => shared_line(a, row, x),
            }
            &&& shared_line(b, col, y)
        }
}

fn load_shared(rows: &[[Float; 8]], line: usize, x: &mut [Float; 16])
    requires
        2 * line + 1 < rows.len(),
    ensures
        shared_line(rows, line as int, final(x)@),
{
    let mut k = 0usize;
    while k < 16
        invariant
            k <= 16,
            2 * line + 1 < rows.len(),
            forall|j: int| 0 <= j < k ==> #[trigger] x@[j] == rows[2 * line + j / 8][j % 8],
        decreases 16 - k,
    {
        x[k] = rows[2 * line + k / 8][k % 8];
        k += 1;
    }
}

fn load_registers(f: &Fragments, warps: &[Warp], row: usize, x: &mut [Float; 16]) -> (out: Option<
    (),
>)
    requires
        f.sources() is Some && f.sources()->Some_0.len() == 4,
        warps.len() == 4,
        forall|w: int| 0 <= w < 4 ==> (#[trigger] warps[w]).pairs@.len() == 32,
        row < 64,
    ensures
        out is Some ==> forall|k: int|
            0 <= k < 16 ==> register_at(
                warps,
                f.sources()->Some_0,
                row as int,
                k,
                #[trigger] final(x)@[k],
            ),
{
    let mut k = 0usize;
    while k < 16
        invariant
            k <= 16,
            row < 64,
            f.sources() is Some && f.sources()->Some_0.len() == 4,
            warps.len() == 4,
            forall|w: int| 0 <= w < 4 ==> (#[trigger] warps[w]).pairs@.len() == 32,
            forall|j: int|
                0 <= j < k ==> register_at(
                    warps,
                    f.sources()->Some_0,
                    row as int,
                    j,
                    #[trigger] x@[j],
                ),
        decreases 16 - k,
    {
        let src = f.a_source(row, k)?;
        let bank = &warps[src.thread / 32].pairs[src.thread % 32];
        let id = src.reg.id as usize;
        if id >= bank.len() {
            return None;
        }
        let Some(pair) = &bank[id] else {
            return None;
        };
        x[k] = pair[src.half];
        proof {
            crate::model_proofs::fragments::warpgroup::lemma_a_slot(row as int, k as int);
            assert(register_at(warps, f.sources()->Some_0, row as int, k as int, x@[k as int]));
        }
        k += 1;
    }
    Some(())
}

pub(super) open spec fn staged(
    arch: TargetArch,
    f: &Fragments,
    warps: &[Warp],
    a: &[[Float; 8]],
    b: &[[Float; 8]],
    values: Seq<Float>,
) -> bool {
    let slots = f.destinations().len() as int;
    &&& shape(arch, f, warps, a, b)
    &&& values.len() == 128 * slots
    &&& forall|i: int|
        0 <= i < values.len() ==> cell(
            arch,
            f,
            warps,
            a,
            b,
            i / slots,
            i % slots,
            #[trigger] values[i],
        )
}

pub(super) proof fn lemma_cell(
    arch: TargetArch,
    f: &Fragments,
    warps: &[Warp],
    a: &[[Float; 8]],
    b: &[[Float; 8]],
    values: Seq<Float>,
    thread: int,
    slot: int,
)
    requires
        staged(arch, f, warps, a, b, values),
        0 <= thread < 128,
        0 <= slot < f.width() / 2,
    ensures
        ({
            let i = thread * (f.width() / 2) + slot;
            &&& 0 <= i < values.len()
            &&& cell(arch, f, warps, a, b, thread, slot, values[i])
        }),
{
    hide(cell);
    let n = f.width() / 2;
    let i = thread * n + slot;
    lemma_mul_inequality(0, thread, n);
    lemma_mul_inequality(thread + 1, 128, n);
    lemma_mul_is_distributive_add_other_way(n, thread, 1);
    lemma_fundamental_div_mod_converse(i, n, thread, slot);
    assert(cell(arch, f, warps, a, b, i / n, i % n, values[i]));
}

/// Build the whole group in thread-major, D-operand order. On any failure
/// the private prefix is dropped; even the last dot still sees the old banks.
pub(super) fn stage(
    arch: TargetArch,
    f: &Fragments,
    warps: &[Warp],
    a: &[[Float; 8]],
    b: &[[Float; 8]],
) -> (out: Option<Vec<Float>>)
    ensures
        out is Some ==> staged(arch, f, warps, a, b, out->Some_0@),
{
    let (slots, rs) = f.layout();
    if !target_supports_wgmma(arch) || slots > 128 || !emit::wgmma_bf16_shape(
        2 * slots as u32,
        slots,
    ) || warps.len() != 4 || b.len() != 4 * slots || a.len() != (if rs {
        0
    } else {
        128
    }) {
        return None;
    }
    let mut w = 0usize;
    while w < 4
        invariant
            w <= 4,
            warps.len() == 4,
            forall|j: int|
                0 <= j < w ==> (#[trigger] warps[j]).lanes@.len() == 32 && warps[j].pairs@.len()
                    == 32 && exists|bank: &[Vec<Option<[Float; 2]>>]| #[trigger]
                    bank@ == warps[j].pairs@,
        decreases 4 - w,
    {
        if warps[w].lanes.len() != 32 || warps[w].pairs.len() != 32 {
            return None;
        }
        let _src = warps[w].pairs.as_slice();
        assert(exists|bank: &[Vec<Option<[Float; 2]>>]| #[trigger] bank@ == warps[w as int].pairs@);
        w += 1;
    }
    let z = immediate(0)?;
    proof {
        verimath_check::model_proofs::rounding::lemma_zero(false);
        assert(zero(z));
        assert(shape(arch, f, warps, a, b));
    }
    let mut x = [z;16];
    let mut y = [z;16];
    let mut values = Vec::with_capacity(128 * slots);
    while values.len() < 128 * slots
        invariant
            shape(arch, f, warps, a, b),
            slots == f.destinations().len(),
            rs == (f.sources() is Some),
            zero(z),
            values.len() <= 128 * slots,
            forall|i: int|
                0 <= i < values.len() ==> cell(
                    arch,
                    f,
                    warps,
                    a,
                    b,
                    i / slots as int,
                    i % slots as int,
                    #[trigger] values@[i],
                ),
        decreases 128 * slots - values.len(),
    {
        let thread = values.len() / slots;
        let slot = values.len() % slots;
        let d = f.cell(thread, slot)?;
        let bank = &warps[thread / 32].lanes[thread % 32].bank;
        let c = match d.c {
            Some(reg) => registers::read(bank, reg)?,
            None => {
                if d.d.id as usize >= bank.len() {
                    return None;
                }
                z
            },
        };
        if rs {
            load_registers(f, warps, d.row, &mut x)?;
        } else {
            load_shared(a, d.row, &mut x);
        }
        load_shared(b, d.col, &mut y);
        let r = tensor::dot(arch, x.as_slice(), y.as_slice(), c)?;
        assert(tensor::dot_correct(arch, x@, y@, c, r));
        assert(cell(arch, f, warps, a, b, thread as int, slot as int, r));
        values.push(r);
    }
    Some(values)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::{
        replay::{coordinates, State},
        tensor::warpgroup::decode,
        tests::{inputs, program},
    };
    use verikernel_model::ir::{KernelInst, Reg64, RegF32};
    use verimath_check::numerics::affine;

    const ARCH: TargetArch = TargetArch::Sm90a;

    fn number(x: i32) -> Float {
        immediate((x as f32).to_bits()).unwrap()
    }

    fn expect(x: Float, n: i32) {
        assert!(affine::equivalent(x.ideal, number(n).ideal), "{x:?} != {n}");
    }

    fn mma(n_dim: u32, rs: bool, scale_d: bool) -> KernelInst {
        let d_regs = (0..n_dim / 2)
            .map(|s| RegF32 {
                id: 2 + (s + 1) % (n_dim / 2),
            })
            .collect::<Vec<_>>()
            .into();
        let desc_b = Reg64 { id: 1 };
        if rs {
            KernelInst::WgmmaMmaAsyncRsBf16 {
                d_regs,
                a_r4: [2, 4, 1, 6].map(|id| Reg32 { id }),
                desc_b,
                n_dim,
                scale_d,
                trans_b: false,
            }
        } else {
            KernelInst::WgmmaMmaAsyncSsBf16 {
                d_regs,
                desc_a: Reg64 { id: 0 },
                desc_b,
                n_dim,
                scale_d,
                trans_a: false,
                trans_b: false,
            }
        }
    }

    fn group(inst: &KernelInst) -> (Fragments<'_>, Vec<Warp>) {
        let (s, mut l) = inputs(ARCH);
        l.block[0] = 256;
        let mut p = program(vec![]);
        p.reg_r_count = 7;
        p.reg_f_count = 130;
        let f = decode(&p, &l, 1, inst).unwrap();
        let mut warps = Vec::new();
        for w in 4..8 {
            let coords = std::array::from_fn(|i| coordinates(&l, w * 32 + i as u64).unwrap());
            let lanes = coords
                .iter()
                .map(|&c| State::new(&s, &p, &l, c).unwrap())
                .collect();
            warps.push(Warp {
                lanes,
                pairs: vec![vec![None; 7]; 32],
                coords,
                pc: 0,
                steps: 0,
            });
        }
        (f, warps)
    }

    #[test]
    fn ss_uses_each_old_accumulator_and_both_halves_of_each_line() {
        let inst = mma(24, false, true);
        let (f, mut warps) = group(&inst);
        let old = |t: usize, s: usize| 32 * t as i32 + s as i32 - 2000;
        for t in 0..128 {
            for s in 0..12 {
                warps[t / 32].lanes[t % 32].bank[2 + (s + 1) % 12] = Some(number(old(t, s)));
            }
        }
        let mut a = vec![[number(0); 8]; 128];
        let mut b = vec![[number(0); 8]; 48];
        for i in 0..64 {
            a[2 * i][1] = number(i as i32 + 1);
            a[2 * i + 1][6] = number(-(i as i32 + 2));
        }
        for j in 0..24 {
            b[2 * j][1] = number(3 * j as i32 + 3);
            b[2 * j + 1][6] = number(j as i32 + 5);
        }
        let values = stage(ARCH, &f, &warps, &a, &b).unwrap();
        assert_eq!(values.len(), 128 * 12);
        for t in 0..128 {
            for s in 0..12 {
                let i = (16 * (t / 32) + t / 4 % 8 + 8 * (s / 2 % 2)) as i32;
                let j = (8 * (s / 4) + 2 * (t % 4) + s % 2) as i32;
                expect(
                    values[12 * t + s],
                    old(t, s) + (i + 1) * (3 * j + 3) - (i + 2) * (j + 5),
                );
            }
        }
        b.swap(0, 1);
        let swapped = stage(ARCH, &f, &warps, &a, &b).unwrap();
        expect(swapped[0], old(0, 0));
        expect(swapped[1], old(0, 1) - 6);
    }

    #[test]
    fn rs_uses_the_source_lane_and_upper_pair_of_the_correct_warp() {
        let inst = mma(8, true, false);
        let (f, mut warps) = group(&inst);
        for w in &mut warps {
            for row in &mut w.pairs {
                for id in [2, 4, 1, 6] {
                    row[id] = Some([number(0); 2]);
                }
            }
        }
        // D[63,0] belongs to lane 28 of the last warp, while k=7,14,15
        // all read lane 31 there. Neither its old D nor an earlier warp contributes.
        warps[3].lanes[28].bank[5] = Some(number(100));
        warps[3].pairs[31][4] = Some([number(3), number(11)]);
        warps[3].pairs[31][6] = Some([number(5), number(-7)]);
        let mut b = [[number(0); 8]; 16];
        b[0][7] = number(2);
        b[1][6] = number(3);
        b[1][7] = number(4);
        let values = stage(ARCH, &f, &warps, &[], &b).unwrap();
        expect(values[124 * 4 + 2], 9);
        expect(values[28 * 4 + 2], 0);
        expect(values[124 * 4 + 3], 0);
        warps[3].pairs[31].swap(4, 6);
        expect(stage(ARCH, &f, &warps, &[], &b).unwrap()[124 * 4 + 2], 39);
        assert!(stage(ARCH, &f, &warps, &b, &b).is_none());
        warps[3].pairs[31][6] = None;
        assert!(stage(ARCH, &f, &warps, &[], &b).is_none());
        warps[3].pairs[31].truncate(6);
        assert!(stage(ARCH, &f, &warps, &[], &b).is_none());
    }

    #[test]
    fn exact_group_and_row_shapes_and_unscaled_d_extent_are_required() {
        let inst = mma(256, false, false);
        let (f, mut warps) = group(&inst);
        let a = vec![[number(0); 8]; 128];
        let b = vec![[number(0); 8]; 512];
        let values = stage(ARCH, &f, &warps, &a, &b).unwrap();
        assert_eq!(values.len(), 128 * 128);
        expect(values[128 * 128 - 1], 0);
        assert!(stage(TargetArch::Sm90, &f, &warps, &a, &b).is_none());
        assert!(stage(ARCH, &f, &warps, &a[..127], &b).is_none());
        assert!(stage(ARCH, &f, &warps, &a, &b[..511]).is_none());
        assert!(stage(ARCH, &f, &warps[..3], &a, &b).is_none());
        warps[0].lanes[0].bank.pop();
        assert!(stage(ARCH, &f, &warps, &a, &b).is_none());
        warps[0].lanes[0].bank.push(None);
        let lane = warps[1].lanes.pop().unwrap();
        assert!(stage(ARCH, &f, &warps, &a, &b).is_none());
        warps[1].lanes.push(lane);
        warps[2].pairs.pop();
        assert!(stage(ARCH, &f, &warps, &a, &b).is_none());
    }

    #[test]
    fn last_cell_failure_returns_no_prefix_and_preserves_old_banks() {
        let inst = mma(8, false, true);
        let (f, mut warps) = group(&inst);
        for w in &mut warps {
            for lane in &mut w.lanes {
                lane.bank[2..6].fill(Some(number(-1)));
            }
        }
        let a = vec![[number(1); 8]; 128];
        let b = [[number(1); 8]; 16];
        warps[3].lanes[31].bank[2] = None;
        assert!(stage(ARCH, &f, &warps, &a, &b).is_none());
        warps[3].lanes[31].bank[2] = immediate(0x7f7f_ffff);
        assert!(stage(ARCH, &f, &warps, &a, &b).is_none());
        expect(warps[0].lanes[0].bank[3].unwrap(), -1);
        warps[3].lanes[31].bank[2] = Some(number(-20));
        let values = stage(ARCH, &f, &warps, &a, &b).unwrap();
        expect(values[0], 15);
        expect(values[511], -4);
        expect(warps[3].lanes[31].bank[2].unwrap(), -20);
    }
}
