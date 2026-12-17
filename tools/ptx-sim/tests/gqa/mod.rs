#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

//! A TMA producer and two consumer warpgroups share a ring of 64-key K/V tiles.

mod sm120a;
mod sm90a;

use crate::sota_dsl::{advance_ring_slot, init_ring_mbarriers, offset};
pub use sm90a::wgmma_kernel;
pub use sm120a::{AttentionSchedule, mma_kernel};
use std::array::from_fn;
use verikernel_dsl::{
    ExternSmemArena, KernelBuilder, Mbarrier, Pred, Reg32, RegF32, SmemAlign, SmemRegion,
    SmemSlice, TensorMapHandle,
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

struct Storage {
    maps: [TensorMapHandle; 4],
    seq_len: Reg32,
    query: SmemSlice,
    kv: SmemSlice,
    output: Vec<SmemRegion>,
    ready: Mbarrier,
    full: SmemRegion,
    empty: SmemRegion,
}

fn declarations(hopper: bool, slots: u32) -> (KernelBuilder, Storage) {
    let (mut kb, align) = if hopper {
        (KernelBuilder::new_sm90a("gqa"), SmemAlign::B128)
    } else {
        let mut kb = KernelBuilder::new("gqa");
        kb.maxnreg(168);
        (kb, SmemAlign::B1024)
    };
    let mut arena = ExternSmemArena::declare_aligned(&mut kb, "smem_qkv", align);
    let query = arena.alloc(SLAB, align);
    let kv = arena.alloc(slots * SLAB, align);
    let maps = ["tmap_q", "tmap_k", "tmap_v", "tmap_o"].map(|name| kb.param_tensor_map(name));
    let seq_len = kb.param_u32("seq_len");
    let output = (0..if hopper { 4 } else { 0 })
        .map(|i| {
            kb.declare_shared(format!("s_o{i}"), SmemAlign::B128, "b8", TILE)
                .expect("attention output tile")
        })
        .collect();
    let ready = Mbarrier::declare(&mut kb, "q_mb").expect("query barrier");
    let full = kb
        .declare_shared("full_mb", SmemAlign::B16, "b64", slots)
        .expect("full slot barriers");
    let empty = kb
        .declare_shared("empty_mb", SmemAlign::B16, "b64", slots)
        .expect("empty slot barriers");
    (
        kb,
        Storage {
            maps,
            seq_len,
            query,
            kv,
            output,
            ready,
            full,
            empty,
        },
    )
}

struct Threads {
    tid: Reg32,
    lane: Reg32,
    group: Reg32,
    warp: Reg32,
    row: Reg32,
    col: Reg32,
}

fn threads(kb: &mut KernelBuilder) -> Threads {
    let tid = kb.tid_x();
    let lane = kb.laneid();
    let warp_id = kb.shr_u32_imm(tid, 5);
    let group = kb.shr_u32_imm(tid, 7);
    let warp = kb.and_b32_imm(warp_id, 3);
    let row = kb.shr_u32_imm(lane, 2);
    let pair = kb.and_b32_imm(lane, 3);
    let col = kb.shl_b32_imm(pair, 1);
    Threads {
        tid,
        lane,
        group,
        warp,
        row,
        col,
    }
}

fn quadrants(kb: &mut KernelBuilder, base: Reg32) -> [Reg32; 4] {
    [0, TILE, 2 * TILE, 3 * TILE].map(|bytes| offset(kb, base, bytes))
}

struct Transfers {
    key_step: u32,
    slots: u32,
    limit: Reg32,
    full: Reg32,
    empty: Reg32,
    q: Reg32,
    kv: Reg32,
    leader: Pred,
    columns: [Reg32; 2],
    head: Reg32,
    kv_head: Reg32,
    batch: Reg32,
    row: Reg32,
    bottom: Option<Reg32>,
}

impl Transfers {
    fn start(
        kb: &mut KernelBuilder,
        storage: &Storage,
        threads: &Threads,
        slots: u32,
        control: Control,
    ) -> Self {
        let hopper = !storage.output.is_empty();
        let (tile, head, batch) = if hopper {
            (kb.ctaid_x(), kb.ctaid_y(), kb.ctaid_z())
        } else {
            let head = kb.ctaid_x();
            let batch = kb.ctaid_y();
            let index = kb.ctaid_z();
            let count = kb.nctaid_z();
            let one = kb.const_u32(1);
            let last = kb.sub_u32(count, one);
            (kb.sub_u32(last, index), head, batch)
        };
        let kv_head = kb.shr_u32_imm(head, 2);
        let row = kb.shl_b32_imm(tile, 7);
        let bottom = hopper.then(|| kb.add_u32_imm(row, 64));
        let end = kb.add_u32_imm(row, 128);
        let limit = kb.min_u32(storage.seq_len, end);
        let columns = [kb.const_u32(0), kb.const_u32(64)];
        let full = kb.smem_base(&storage.full);
        let empty = kb.smem_base(&storage.empty);
        let q = storage.query.addr(kb);
        let kv = storage.kv.addr(kb);
        let leader = kb.setp_eq_u32_imm(threads.tid, 0);
        let ready = &storage.ready;
        kb.if_then(leader, |kb| {
            ready.init_cta_nofence(kb, 1);
            init_ring_mbarriers(kb, full, empty, slots);
            kb.fence_mbarrier_init_release_cluster();
        });
        kb.bar_sync();
        kb.if_then(leader, |kb| {
            // Hopper groups Q quadrants by row, Blackwell by column.
            let rows = [row, bottom.unwrap_or_else(|| kb.add_u32_imm(row, 64))];
            if hopper {
                ready.expect_tx_cta(kb, SLAB);
            }
            let addresses = quadrants(kb, q);
            if !hopper {
                ready.expect_tx_cta(kb, SLAB);
            }
            for (i, addr) in addresses.into_iter().enumerate() {
                let (r, c) = if hopper {
                    (i / 2, i % 2)
                } else {
                    (i % 2, i / 2)
                };
                storage.maps[0]
                    .load_g2s(kb, addr, &[columns[c], rows[r], head, batch], ready)
                    .unwrap();
            }
        });
        ready.wait_parity(kb, 0);
        Self {
            slots,
            key_step: if control == Control::SkipSecondKvTile {
                128
            } else {
                64
            },
            limit,
            full,
            empty,
            q,
            kv,
            leader,
            columns,
            head,
            kv_head,
            batch,
            row,
            bottom,
        }
    }

    fn barriers(&self, kb: &mut KernelBuilder, slot: Reg32) -> (Mbarrier, Mbarrier) {
        let index = kb.shl_b32_imm(slot, 3);
        (
            Mbarrier::from_addr(kb.add_u32(self.full, index)),
            Mbarrier::from_addr(kb.add_u32(self.empty, index)),
        )
    }

    fn kv_quadrants(&self, kb: &mut KernelBuilder, slot: Reg32) -> [Reg32; 4] {
        let bytes = kb.shl_b32_imm(slot, 15);
        let base = kb.add_u32(self.kv, bytes);
        quadrants(kb, base)
    }

    fn produce(&self, kb: &mut KernelBuilder, storage: &Storage) {
        let key = kb.const_u32(0);
        let slot = kb.const_u32(0);
        let parity = kb.const_u32(1);
        kb.while_lt_u32_step(key, self.limit, self.key_step, |kb, key| {
            let (full, empty) = self.barriers(kb, slot);
            empty.wait_parity_reg(kb, parity);
            kb.if_then(self.leader, |kb| {
                let addresses = self.kv_quadrants(kb, slot);
                full.expect_tx_cta(kb, SLAB);
                for (i, addr) in addresses.into_iter().enumerate() {
                    let coords = [self.columns[i % 2], key, self.kv_head, self.batch];
                    storage.maps[1 + i / 2]
                        .load_g2s(kb, addr, &coords, &full)
                        .unwrap();
                }
            });
            advance_ring_slot(kb, slot, parity, self.slots);
        });
    }

    fn consume(
        &self,
        kb: &mut KernelBuilder,
        body: impl FnOnce(&mut KernelBuilder, Reg32, [Reg32; 4], Mbarrier),
    ) {
        let key = kb.const_u32(0);
        let slot = kb.const_u32(0);
        let parity = kb.const_u32(0);
        kb.while_lt_u32_step(key, self.limit, self.key_step, |kb, key| {
            let (full, empty) = self.barriers(kb, slot);
            full.wait_parity_reg(kb, parity);
            let addresses = self.kv_quadrants(kb, slot);
            body(kb, key, addresses, empty);
            advance_ring_slot(kb, slot, parity, self.slots);
        });
    }

    fn store(&self, kb: &mut KernelBuilder, storage: &Storage) {
        kb.bar_sync();
        kb.fence_proxy_async_shared_cta();
        kb.if_then(self.leader, |kb| {
            let rows = [
                self.row,
                self.bottom.unwrap_or_else(|| kb.add_u32_imm(self.row, 64)),
            ];
            let addresses = if storage.output.is_empty() {
                quadrants(kb, self.q)
            } else {
                from_fn(|i| kb.smem_base(&storage.output[i]))
            };
            for (i, addr) in addresses.into_iter().enumerate() {
                let coords = [self.columns[i % 2], rows[i / 2], self.head, self.batch];
                storage.maps[3].store_s2g(kb, &coords, addr).unwrap();
            }
            kb.cp_async_bulk_commit_group();
            kb.cp_async_bulk_wait_group(0);
        });
    }
}

fn mask(
    kb: &mut KernelBuilder,
    scores: &mut [RegF32],
    rows: [Reg32; 2],
    key: Reg32,
    col: Reg32,
    conditional: bool,
) {
    let first = kb.add_u32(key, col);
    for (i, quad) in scores.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let left = offset(kb, first, i as u32 * 8);
        let right = kb.add_u32_imm(left, 1);
        let guards: [_; 4] = from_fn(|j| kb.setp_gt_u32([left, right][j % 2], rows[j / 2]));
        let masked: [_; 4] = from_fn(|j| kb.selp_f32_imm(-1e20, quad[j], guards[j]));
        for (dst, src) in quad.iter_mut().zip(masked) {
            if conditional {
                kb.assign_f32(*dst, src);
            } else {
                *dst = src;
            }
        }
    }
}

struct Row {
    max: RegF32,
    sum: RegF32,
}

struct Update {
    max: RegF32,
    alpha: RegF32,
    weights: [RegF32; 16],
}

impl Row {
    fn new(kb: &mut KernelBuilder) -> Self {
        Self {
            max: kb.const_f32(-1e30),
            sum: kb.const_f32(0.0),
        }
    }

    fn update(
        &self,
        kb: &mut KernelBuilder,
        scores: &[RegF32],
        row: usize,
        log2_scores: bool,
        offsets: [u32; 2],
    ) -> Update {
        let reduce =
            |kb: &mut KernelBuilder,
             values: [RegF32; 16],
             combine: fn(&mut KernelBuilder, RegF32, RegF32) -> RegF32| {
                let mut acc = combine(kb, values[0], values[1]);
                for pair in values[2..].as_chunks::<2>().0 {
                    let other = combine(kb, pair[0], pair[1]);
                    acc = combine(kb, acc, other);
                }
                for delta in offsets {
                    let peer = kb.shfl_bfly_f32(acc, delta);
                    acc = combine(kb, acc, peer);
                }
                acc
            };
        let values = from_fn(|i| scores[(i / 2) * 4 + row * 2 + i % 2]);
        let tile_max = reduce(kb, values, KernelBuilder::max_f32);
        let max = kb.max_f32(self.max, tile_max);
        let mut weight = |x| {
            let delta = kb.sub_f32(x, max);
            let exponent = if log2_scores {
                delta
            } else {
                kb.mul_f32_imm(delta, std::f32::consts::LOG2_E)
            };
            kb.ex2_approx_ftz_f32(exponent)
        };
        let alpha = weight(self.max);
        let weights = values.map(weight);
        let sum = reduce(kb, weights, KernelBuilder::add_f32);
        kb.fma_f32_into(self.sum, self.sum, alpha, sum);
        Update {
            max,
            alpha,
            weights,
        }
    }
}

fn pack_weights(kb: &mut KernelBuilder, updates: &[Update; 2]) -> [[Reg32; 4]; 4] {
    from_fn(|i| {
        from_fn(|j| {
            let pair = i * 4 + j / 2 * 2;
            let w = &updates[j % 2].weights;
            kb.cvt_rn_bf16x2_f32(w[pair + 1], w[pair])
        })
    })
}
