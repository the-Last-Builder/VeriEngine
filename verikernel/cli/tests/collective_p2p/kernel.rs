//! Rank-specialized peer kernels. One logical BF16 shard or mailbox
//! occupies each 16-byte slice. The three tables contain 64-bit bases.
use verikernel::{CmpOp, Def, Kernel, Launch, Reg, Reg64, RegF32, Result, Submission, build};
use verikernel_check::collective::{Epoch, Family, MailboxRing};
use verimath::{
    Contract, CoreDy, CoreValueRange, Int, Real, Storage, Tensor, TolerancePolicy, ToleranceScale,
    Value, function,
};

// This projection declares the local buffers. The collective checker
// supplies the reduction or gather semantics over the whole group.
#[function(outputs(y,next = flags))]
fn symmetric(x: Value<Real, 1>, flags: Value<Int, 1>) -> (Value<Real, 1>, Value<Int, 1>) {
    (x, flags)
}

struct Tables<'k> {
    x: Def<'k, Reg64>,
    flags: Def<'k, Reg64>,
    y: Def<'k, Reg64>,
    tmp: Reg<'k, Reg64>,
    sums: Vec<Reg<'k, RegF32>>,
}

impl<'k> Tables<'k> {
    fn address(
        &self,
        k: &mut Kernel<'k>,
        table: Def<'k, Reg64>,
        peer: u32,
        index: u32,
    ) -> Result<Def<'k, Reg64>> {
        let entry = k.add_u64_imm(self.tmp, table, 8 * u64::from(peer))?;
        let base = k.ld_global_u64(self.tmp, entry)?;
        k.add_u64_imm(self.tmp, base, 16 * u64::from(index))
    }

    fn sum(&self, k: &mut Kernel<'k>, j: u32, first: u32, count: u32) -> Result<Def<'k, RegF32>> {
        let dst = self.sums[first as usize];
        if count == 1 {
            let addr = self.address(k, self.x, first, j)?;
            return k.ld_global_bf16_to_f32(dst, addr);
        }
        let left = self.sum(k, j, first, count / 2)?;
        let right = self.sum(k, j, first + count / 2, count / 2)?;
        k.add_rn_f32(dst, left, right)
    }

    fn store(&self, k: &mut Kernel<'k>, rank: u32, j: u32, value: Def<'k, RegF32>) -> Result<()> {
        let dst = self.address(k, self.y, rank, j)?;
        k.st_global_f32_as_bf16(dst, value)
    }

    fn reduce(&self, k: &mut Kernel<'k>, rank: u32, j: u32) -> Result<()> {
        let value = self.sum(k, j, 0, self.sums.len() as u32)?;
        self.store(k, rank, j, value)
    }

    fn gather(&self, k: &mut Kernel<'k>, rank: u32, j: u32, source: Def<'k, Reg64>) -> Result<()> {
        let src = self.address(k, source, j, j)?;
        let value = k.ld_global_bf16_to_f32(self.sums[0], src)?;
        self.store(k, rank, j, value)
    }

    fn run(&self, k: &mut Kernel<'k>, rank: u32, family: Family, ep: Epoch) -> Result<()> {
        let n = self.sums.len() as u32;
        let (tag, ready, seen, hit, p) = (k.r()?, k.r()?, k.r()?, k.r()?, k.pred()?);
        let word = k.mov_u32(tag, ep.word)?;
        let mut all = k.mov_u32(ready, 1)?;
        if family == Family::TwoShotAllReduce {
            self.reduce(k, rank, rank)?;
        }
        let peers = (0..n).filter(|&c| c != rank);
        for q in peers.clone() {
            let dst = self.address(k, self.flags, q, ep.slot * n + rank)?;
            k.st_release_sys_global_u32(dst, word)?;
        }
        for c in peers {
            let src = self.address(k, self.flags, rank, ep.slot * n + c)?;
            // Carry every result into the guard so all four system loads
            // remain observable after assembly.
            let probe = |k: &mut Kernel<'k>| {
                let observed = k.ld_acquire_sys_global_u32(seen, src)?;
                k.setp_u32(p, CmpOp::Eq, observed, word)
            };
            let fresh = probe(k)?;
            let mut found = k.selp_u32(hit, all, 0, fresh)?;
            for _ in 1..3 {
                let fresh = probe(k)?;
                found = k.selp_u32(hit, all, found, fresh)?;
            }
            let fresh = probe(k)?;
            all = k.selp_u32(ready, all, found, fresh)?;
        }
        let complete = k.setp_u32(p, CmpOp::Eq, all, 1)?;
        k.if_then(complete, |k| {
            for j in 0..n {
                match family {
                    Family::AllReduce => self.reduce(k, rank, j)?,
                    Family::TwoShotAllReduce if j != rank => self.gather(k, rank, j, self.y)?,
                    Family::ReduceScatter if j == rank => self.reduce(k, rank, j)?,
                    Family::AllGather => self.gather(k, rank, j, self.x)?,
                    _ => {}
                }
            }
            Ok(())
        })
    }
}

pub(super) fn author(ring: &MailboxRing, family: Family) -> Vec<Submission> {
    let n = ring.layout().world_size;
    let shape = [8 * u64::from(n)];
    let tolerance = if family == Family::AllGather {
        TolerancePolicy::ExactBits
    } else {
        TolerancePolicy::Bounded {
            abs_tol: CoreDy {
                m: 4097 * i128::from(n),
                e: -20,
            },
            rel_tol: CoreDy { m: 0, e: 0 },
            scale: ToleranceScale::Exact,
        }
    };
    let mut x = Tensor::bf16(shape);
    if family != Family::AllGather {
        x = x.range(CoreValueRange {
            lo: CoreDy { m: -1, e: 0 },
            hi: CoreDy { m: 1, e: 0 },
        });
    }
    let op = symmetric::freeze(
        symmetric::Tensors {
            x,
            flags: Tensor::new(Storage::U32, shape).tolerance(TolerancePolicy::ExactBits),
            y: Tensor::bf16(shape),
        },
        Contract::algebraic(tolerance),
    )
    .expect("symmetric storage");
    (0..n)
        .map(|rank| {
            build(
                &op,
                Launch::scalar("peer_exchange", ring.layout().target),
                |k, op| {
                    let ports = op.ports();
                    let (x, flags, y) = (k.rd()?, k.rd()?, k.rd()?);
                    let tables = Tables {
                        x: k.peer_ptr_table(x, ports.x, n)?,
                        flags: k.peer_ptr_table(flags, ports.flags, n)?,
                        y: k.peer_ptr_table(y, ports.y, n)?,
                        tmp: k.rd()?,
                        sums: (0..n).map(|_| k.f32()).collect::<Result<Vec<_>>>()?,
                    };
                    tables.run(k, rank, family, ring.next_epoch())
                },
            )
            .expect("author peer program")
        })
        .collect()
}
