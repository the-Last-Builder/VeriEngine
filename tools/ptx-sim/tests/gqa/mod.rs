#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

//! A TMA producer and two consumer warpgroups share a ring of 64-key K/V tiles.

mod sm120a;
mod sm90a;

use crate::sota_dsl::{offset, try_array};
pub use sm90a::wgmma_kernel;
pub use sm120a::{AttentionSchedule, mma_kernel};
use verikernel::{
    CmpOp, Def, Kernel, Launch, LaunchConfig, MbarrierRing, Pred, Reg32, RegF32, Result, SharedB8,
    SharedSlice, SpecialReg, SwizzleKind, TargetArch, TensorDescriptor,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Control {
    Original,
    SkipSecondKvTile,
    SwapPvFragment,
    OmitFirstQk,
    OmitDiagonalMask,
    SequentialPv,
}

pub const SLAB: u32 = 4 * TILE;
const TILE: u32 = 64 * 64 * 2;

struct Storage<'k> {
    descs: [TensorDescriptor<'k, 4>; 4],
    seq_len: Def<'k, Reg32>,
    query: SharedSlice<'k>,
    kv: SharedSlice<'k>,
    output: Vec<SharedB8<'k>>,
    ready: SharedB8<'k>,
    ring: MbarrierRing<'k>,
}

fn launch_config(hopper: bool) -> LaunchConfig<'static> {
    let base = Launch {
        entry: "gqa",
        target: if hopper {
            TargetArch::Sm90a
        } else {
            TargetArch::Sm120a
        },
        grid: [1, 1, 1],
        block: [384, 1, 1],
    };
    if hopper {
        LaunchConfig::from(base)
    } else {
        base.with_maxnreg(168)
    }
}

fn declarations<'k>(k: &mut Kernel<'k>, hopper: bool, slots: u32) -> Result<Storage<'k>> {
    let align = if hopper { 128 } else { 1024 };
    let mut arena = k.shared_arena((1 + slots) * SLAB, align)?;
    let query = arena.alloc(SLAB, align)?;
    let kv = arena.alloc(slots * SLAB, align)?;
    let names = ["tmap_q", "tmap_k", "tmap_v", "tmap_o"];
    let descs = try_array(|i| {
        let map = k.param_tensor_map(
            names[i],
            [64, 64, 1, 1],
            [1, 1, 1, 1],
            SwizzleKind::Xor128B,
            false,
        )?;
        let rd = k.rd()?;
        k.ld_param_tensor_map(rd, map)
    })?;
    let seq_r = k.r()?;
    let seq_len = k.param_u32(seq_r, "seq_len")?;
    let mut output = Vec::with_capacity(if hopper { 4 } else { 0 });
    if hopper {
        for _ in 0..4 {
            output.push(k.shared_b8_aligned(TILE, 128)?);
        }
    }
    let ready = k.shared_b8(8)?;
    let ring = MbarrierRing::declare(k, slots)?;
    Ok(Storage {
        descs,
        seq_len,
        query,
        kv,
        output,
        ready,
        ring,
    })
}

struct Threads<'k> {
    tid: Def<'k, Reg32>,
    lane: Def<'k, Reg32>,
    group: Def<'k, Reg32>,
    warp: Def<'k, Reg32>,
    row: Def<'k, Reg32>,
    col: Def<'k, Reg32>,
}

fn threads<'k>(k: &mut Kernel<'k>) -> Result<Threads<'k>> {
    let (tid_r, lane_r, wid_r, grp_r, warp_r, row_r, pair_r, col_r) = (
        k.r()?,
        k.r()?,
        k.r()?,
        k.r()?,
        k.r()?,
        k.r()?,
        k.r()?,
        k.r()?,
    );
    let tid = k.read_special(tid_r, SpecialReg::TidX)?;
    let lane = k.read_special(lane_r, SpecialReg::LaneId)?;
    let warp_id = k.shr_u32(wid_r, tid, 5)?;
    let group = k.shr_u32(grp_r, tid, 7)?;
    let warp = k.and_b32(warp_r, warp_id, 3)?;
    let row = k.shr_u32(row_r, lane, 2)?;
    let pair = k.and_b32(pair_r, lane, 3)?;
    let col = k.shl_b32(col_r, pair, 1)?;
    Ok(Threads {
        tid,
        lane,
        group,
        warp,
        row,
        col,
    })
}

fn init_ring_mbarriers<'k>(
    k: &mut Kernel<'k>,
    full: Def<'k, Reg32>,
    empty: Def<'k, Reg32>,
    slots: u32,
) -> Result<()> {
    for slot in 0..slots {
        let full = offset(k, full, slot * 8)?;
        let empty = offset(k, empty, slot * 8)?;
        k.mbarrier_init(full, 1)?;
        k.mbarrier_init(empty, 256)?;
    }
    Ok(())
}

fn quadrants<'k>(k: &mut Kernel<'k>, base: Def<'k, Reg32>) -> Result<[Def<'k, Reg32>; 4]> {
    let offsets = [0, TILE, 2 * TILE, 3 * TILE];
    try_array(|i| offset(k, base, offsets[i]))
}

struct Transfers<'k> {
    key_step: u32,
    limit: Def<'k, Reg32>,
    ring: MbarrierRing<'k>,
    q: Def<'k, Reg32>,
    kv: Def<'k, Reg32>,
    leader: Def<'k, Pred>,
    columns: [Def<'k, Reg32>; 2],
    head: Def<'k, Reg32>,
    kv_head: Def<'k, Reg32>,
    batch: Def<'k, Reg32>,
    row: Def<'k, Reg32>,
    bottom: Option<Def<'k, Reg32>>,
}

impl<'k> Transfers<'k> {
    fn start(
        k: &mut Kernel<'k>,
        storage: &Storage<'k>,
        threads: &Threads<'k>,
        slots: u32,
        control: Control,
    ) -> Result<Self> {
        let hopper = !storage.output.is_empty();
        let (tile, head, batch) = if hopper {
            let (x_r, y_r, z_r) = (k.r()?, k.r()?, k.r()?);
            (
                k.read_special(x_r, SpecialReg::CtaIdX)?,
                k.read_special(y_r, SpecialReg::CtaIdY)?,
                k.read_special(z_r, SpecialReg::CtaIdZ)?,
            )
        } else {
            let (x_r, y_r, z_r, nz_r, one_r, last_r, tile_r) =
                (k.r()?, k.r()?, k.r()?, k.r()?, k.r()?, k.r()?, k.r()?);
            let head = k.read_special(x_r, SpecialReg::CtaIdX)?;
            let batch = k.read_special(y_r, SpecialReg::CtaIdY)?;
            let index = k.read_special(z_r, SpecialReg::CtaIdZ)?;
            let count = k.read_special(nz_r, SpecialReg::NCtaIdZ)?;
            let one = k.mov_u32(one_r, 1)?;
            let last = k.sub_u32(last_r, count, one)?;
            let tile = k.sub_u32(tile_r, last, index)?;
            (tile, head, batch)
        };
        let (kvh_r, row_r) = (k.r()?, k.r()?);
        let kv_head = k.shr_u32(kvh_r, head, 2)?;
        let row = k.shl_b32(row_r, tile, 7)?;
        let bottom = if hopper {
            let b_r = k.r()?;
            Some(k.add_u32(b_r, row, 64)?)
        } else {
            None
        };
        let (end_r, lim_r, c0_r, c1_r, full_r, empty_r, q_r, kv_r, lead_p) = (
            k.r()?,
            k.r()?,
            k.r()?,
            k.r()?,
            k.r()?,
            k.r()?,
            k.r()?,
            k.r()?,
            k.pred()?,
        );
        let end = k.add_u32(end_r, row, 128)?;
        let limit = k.min_u32(lim_r, storage.seq_len, end)?;
        let columns = [k.mov_u32(c0_r, 0)?, k.mov_u32(c1_r, 64)?];
        let full = k.smem_base(full_r, storage.ring.full_region())?;
        let empty = k.smem_base(empty_r, storage.ring.empty_region())?;
        let q = storage.query.addr(k, q_r)?;
        let kv = storage.kv.addr(k, kv_r)?;
        let leader = k.setp_u32(lead_p, CmpOp::Eq, threads.tid, 0)?;
        let ready = storage.ready;
        k.if_then(leader, |k| {
            k.mbarrier_init(ready, 1)?;
            init_ring_mbarriers(k, full, empty, slots)?;
            k.fence_mbarrier_init_release_cluster()
        })?;
        k.bar_sync()?;
        k.if_then(leader, |k| {
            // Hopper groups Q quadrants by row, Blackwell by column.
            let second_row = match bottom {
                Some(b) => b,
                None => {
                    let b_r = k.r()?;
                    k.add_u32(b_r, row, 64)?
                }
            };
            let rows = [row, second_row];
            if hopper {
                k.mbarrier_arrive_expect_tx(ready, SLAB)?;
            }
            let addresses = quadrants(k, q)?;
            if !hopper {
                k.mbarrier_arrive_expect_tx(ready, SLAB)?;
            }
            for (i, addr) in addresses.into_iter().enumerate() {
                let (r, c) = if hopper {
                    (i / 2, i % 2)
                } else {
                    (i % 2, i / 2)
                };
                k.tma_load_g2s(
                    addr,
                    storage.descs[0],
                    [columns[c], rows[r], head, batch],
                    ready,
                )?;
            }
            Ok(())
        })?;
        let wait_p = k.pred()?;
        k.mbarrier_wait_parity(wait_p, ready, 0)?;
        Ok(Self {
            key_step: if control == Control::SkipSecondKvTile {
                128
            } else {
                64
            },
            limit,
            ring: storage.ring,
            q,
            kv,
            leader,
            columns,
            head,
            kv_head,
            batch,
            row,
            bottom,
        })
    }

    fn kv_quadrants(
        &self,
        k: &mut Kernel<'k>,
        slot: Def<'k, Reg32>,
    ) -> Result<[Def<'k, Reg32>; 4]> {
        let (bytes_r, base_r) = (k.r()?, k.r()?);
        let bytes = k.shl_b32(bytes_r, slot, 15)?;
        let base = k.add_u32(base_r, self.kv, bytes)?;
        quadrants(k, base)
    }

    fn produce(&self, k: &mut Kernel<'k>, storage: &Storage<'k>) -> Result<()> {
        let key_r = k.r()?;
        let key0 = k.mov_u32(key_r, 0)?;
        let _ = self.ring.producer_loop(
            k,
            key0,
            self.limit,
            self.key_step,
            [],
            |k, key, slot, full, []| {
                k.if_then(self.leader, |k| {
                    let addresses = self.kv_quadrants(k, slot)?;
                    k.mbarrier_arrive_expect_tx(full, SLAB)?;
                    for (i, addr) in addresses.into_iter().enumerate() {
                        let coords = [self.columns[i % 2], key, self.kv_head, self.batch];
                        k.tma_load_g2s(addr, storage.descs[1 + i / 2], coords, full)?;
                    }
                    Ok(())
                })?;
                Ok([])
            },
        )?;
        Ok(())
    }

    fn consume<const F: usize>(
        &self,
        k: &mut Kernel<'k>,
        carries: [Def<'k, RegF32>; F],
        body: impl FnOnce(
            &mut Kernel<'k>,
            Def<'k, Reg32>,
            [Def<'k, Reg32>; 4],
            Def<'k, Reg32>,
            [Def<'k, RegF32>; F],
        ) -> Result<[Def<'k, RegF32>; F]>,
    ) -> Result<[Def<'k, RegF32>; F]> {
        let key_r = k.r()?;
        let key0 = k.mov_u32(key_r, 0)?;
        let (_, carries) = self.ring.consumer_loop(
            k,
            key0,
            self.limit,
            self.key_step,
            carries,
            |k, key, slot, empty, carries| {
                let addresses = self.kv_quadrants(k, slot)?;
                body(k, key, addresses, empty, carries)
            },
        )?;
        Ok(carries)
    }

    fn store(&self, k: &mut Kernel<'k>, storage: &Storage<'k>) -> Result<()> {
        k.bar_sync()?;
        k.fence_proxy_async_shared_cta()?;
        k.if_then(self.leader, |k| {
            let second_row = match self.bottom {
                Some(b) => b,
                None => {
                    let b_r = k.r()?;
                    k.add_u32(b_r, self.row, 64)?
                }
            };
            let rows = [self.row, second_row];
            let addresses = if storage.output.is_empty() {
                quadrants(k, self.q)?
            } else {
                try_array(|i| {
                    let r = k.r()?;
                    k.smem_base(r, storage.output[i])
                })?
            };
            for (i, addr) in addresses.into_iter().enumerate() {
                let coords = [self.columns[i % 2], rows[i / 2], self.head, self.batch];
                k.tma_store_s2g(storage.descs[3], coords, addr)?;
            }
            k.bulk_commit_group()?;
            k.bulk_wait_group(0)
        })
    }
}

fn mask<'k>(
    k: &mut Kernel<'k>,
    mut scores: [Def<'k, RegF32>; 32],
    rows: [Def<'k, Reg32>; 2],
    key: Def<'k, Reg32>,
    col: Def<'k, Reg32>,
) -> Result<[Def<'k, RegF32>; 32]> {
    let first_r = k.r()?;
    let first = k.add_u32(first_r, key, col)?;
    for i in 0..8 {
        let left = offset(k, first, i as u32 * 8)?;
        let right_r = k.r()?;
        let right = k.add_u32(right_r, left, 1)?;
        let guards: [Def<'k, Pred>; 4] = try_array(|j| {
            let p = k.pred()?;
            k.setp_u32(p, CmpOp::Gt, [left, right][j % 2], rows[j / 2])
        })?;
        for (j, guard) in guards.into_iter().enumerate() {
            let idx = i * 4 + j;
            scores[idx] =
                k.selp_f32(scores[idx].reg(), (-1e20f32).to_bits(), scores[idx], guard)?;
        }
    }
    Ok(scores)
}

#[derive(Clone, Copy)]
struct Row<'k> {
    max: Def<'k, RegF32>,
    sum: Def<'k, RegF32>,
}

struct Update<'k> {
    max: Def<'k, RegF32>,
    sum: Def<'k, RegF32>,
    alpha: Def<'k, RegF32>,
    weights: [Def<'k, RegF32>; 16],
}

impl<'k> Row<'k> {
    fn new(k: &mut Kernel<'k>) -> Result<Self> {
        let (max_r, sum_r) = (k.f32()?, k.f32()?);
        Ok(Self {
            max: k.mov_f32(max_r, (-1e30f32).to_bits())?,
            sum: k.mov_f32(sum_r, 0.0f32.to_bits())?,
        })
    }

    fn update(
        self,
        k: &mut Kernel<'k>,
        scores: &[Def<'k, RegF32>; 32],
        row: usize,
        log2_scores: bool,
        offsets: [u32; 2],
    ) -> Result<Update<'k>> {
        type CombineF32<'a> =
            fn(&mut Kernel<'a>, Def<'a, RegF32>, Def<'a, RegF32>) -> Result<Def<'a, RegF32>>;
        let reduce = |k: &mut Kernel<'k>,
                      values: [Def<'k, RegF32>; 16],
                      combine: CombineF32<'k>|
         -> Result<Def<'k, RegF32>> {
            let mut acc = combine(k, values[0], values[1])?;
            for pair in values[2..].as_chunks::<2>().0 {
                let other = combine(k, pair[0], pair[1])?;
                acc = combine(k, acc, other)?;
            }
            for delta in offsets {
                let peer_r = k.f32()?;
                let peer = k.shfl_bfly_f32(peer_r, acc, delta)?;
                acc = combine(k, acc, peer)?;
            }
            Ok(acc)
        };
        let max_op = |k: &mut Kernel<'k>, a, b| {
            let dst = k.f32()?;
            k.max_f32(dst, a, b)
        };
        let add_op = |k: &mut Kernel<'k>, a, b| {
            let dst = k.f32()?;
            k.add_rn_f32(dst, a, b)
        };
        let values: [Def<'k, RegF32>; 16] =
            std::array::from_fn(|i| scores[(i / 2) * 4 + row * 2 + i % 2]);
        let tile_max = reduce(k, values, max_op)?;
        let max_r = k.f32()?;
        let max = k.max_f32(max_r, self.max, tile_max)?;
        let weight = |k: &mut Kernel<'k>, x: Def<'k, RegF32>| -> Result<Def<'k, RegF32>> {
            let delta_r = k.f32()?;
            let delta = k.sub_rn_f32(delta_r, x, max)?;
            let exponent = if log2_scores {
                delta
            } else {
                let exp_r = k.f32()?;
                k.mul_rn_f32(exp_r, delta, std::f32::consts::LOG2_E.to_bits())?
            };
            let w_r = k.f32()?;
            k.ex2_approx_ftz_f32(w_r, exponent)
        };
        let alpha = weight(k, self.max)?;
        let weights = try_array(|i| weight(k, values[i]))?;
        let sum_tile = reduce(k, weights, add_op)?;
        let sum = k.fma_rn_f32(self.sum.reg(), self.sum, alpha, sum_tile)?;
        Ok(Update {
            max,
            sum,
            alpha,
            weights,
        })
    }
}

fn pack_weights<'k>(
    k: &mut Kernel<'k>,
    updates: &[Update<'k>; 2],
) -> Result<[[Def<'k, Reg32>; 4]; 4]> {
    try_array(|i| {
        try_array(|j| {
            let pair = i * 4 + j / 2 * 2;
            let w = &updates[j % 2].weights;
            let dst = k.r()?;
            k.cvt_rn_bf16x2_f32(dst, w[pair + 1], w[pair])
        })
    })
}
