//! Concrete checks independent of the proof definitions. Run just the
//! scalar operations present in certified peer kernels over a shared image.
use super::{kernel, layout};
use std::collections::BTreeMap;
use verikernel::{CmpOp, Submission, TargetArch};
use verikernel_check::collective::{Family, MailboxRing, check_collective_exchange};
use verikernel_model::ir::{F32Operand, KernelInst, KernelStmt, U32Operand};

type Image = BTreeMap<u64, u64>;
type Tile = Vec<Vec<u16>>;

fn widen(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

fn round_even(x: f32) -> u16 {
    let bits = x.to_bits();
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

#[derive(Default)]
struct Thread {
    rd: [u64; 4],
    r: [u32; 4],
    f: [f32; 8],
    condition: bool,
    polls: BTreeMap<u64, u32>,
}

impl Thread {
    fn word(&self, src: U32Operand) -> u32 {
        match src {
            U32Operand::Imm { val } => val,
            U32Operand::Reg { reg } => self.r[reg.id as usize],
        }
    }

    fn run(
        &mut self,
        body: &[KernelStmt],
        mem: &mut Image,
        initial: &Image,
        delay: &impl Fn(u64) -> u32,
    ) {
        use KernelInst::*;
        for stmt in body {
            let inst = match stmt {
                KernelStmt::Inst { inst, .. } => inst,
                KernelStmt::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    let arm = if self.condition { then_body } else { else_body };
                    self.run(arm, mem, initial, delay);
                    continue;
                }
                _ => panic!("unexpected control flow"),
            };
            match *inst {
                LoadParamU64 { dst_rd, param_id } => {
                    self.rd[dst_rd.id as usize] = initial[&u64::from(param_id)];
                }
                AddU64Imm {
                    dst_rd,
                    lhs_rd,
                    imm64,
                } => {
                    self.rd[dst_rd.id as usize] = self.rd[lhs_rd.id as usize] + imm64;
                }
                LdGlobalU64 { dst_rd, addr_rd } => {
                    self.rd[dst_rd.id as usize] = mem[&self.rd[addr_rd.id as usize]];
                }
                MovU32 { dst_r, src_u32 } => self.r[dst_r.id as usize] = self.word(src_u32),
                StReleaseSysGlobalU32 { addr_rd, val_r } => {
                    mem.insert(
                        self.rd[addr_rd.id as usize],
                        u64::from(self.r[val_r.id as usize]),
                    );
                }
                LdAcquireSysGlobalU32 { dst_r, addr_rd } => {
                    let addr = self.rd[addr_rd.id as usize];
                    let n = self.polls.entry(addr).or_default();
                    let val = if *n < delay(addr) {
                        initial[&addr]
                    } else {
                        mem[&addr]
                    };
                    *n += 1;
                    self.r[dst_r.id as usize] = u32::try_from(val).unwrap();
                }
                SetpU32 {
                    op: CmpOp::Eq,
                    lhs_r,
                    rhs_u32,
                    ..
                } => {
                    self.condition = self.r[lhs_r.id as usize] == self.word(rhs_u32);
                }
                SelpU32 {
                    dst_r,
                    a_u32,
                    b_u32,
                    ..
                } => {
                    self.r[dst_r.id as usize] =
                        self.word(if self.condition { a_u32 } else { b_u32 });
                }
                LdGlobalBf16ToF32 { dst_f, addr_rd, .. } => {
                    let bits = mem[&self.rd[addr_rd.id as usize]];
                    self.f[dst_f.id as usize] = widen(u16::try_from(bits).unwrap());
                }
                AddRnF32 {
                    dst_f,
                    lhs_f,
                    rhs_f32: F32Operand::Reg { reg },
                } => {
                    self.f[dst_f.id as usize] = self.f[lhs_f.id as usize] + self.f[reg.id as usize];
                }
                StGlobalF32AsBf16 { addr_rd, val_f, .. } => {
                    let bits = round_even(self.f[val_f.id as usize]);
                    mem.insert(self.rd[addr_rd.id as usize], u64::from(bits));
                }
                _ => panic!("unexpected operation {inst:?}"),
            }
        }
    }
}

const UNWRITTEN: u16 = 0x7fc1;

fn run(
    ring: &mut MailboxRing,
    mem: &mut Image,
    family: Family,
    values: &Tile,
    delay: impl Fn(u64) -> u32,
) -> Tile {
    let group = kernel::author(ring, family);
    let frames = group.iter().map(Submission::frames).collect::<Vec<_>>();
    let checked = check_collective_exchange(ring, family, &frames).unwrap();
    let bases = &ring.layout().addresses;
    let n = values.len();
    for (b, &table) in bases[..3].iter().enumerate() {
        mem.insert(3 + b as u64, table);
        for r in 0..n {
            mem.insert(table + 8 * r as u64, bases[3 + 3 * r + b]);
        }
    }
    for (r, row) in values.iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            mem.insert(bases[3 + 3 * r] + 16 * j as u64, u64::from(v));
            mem.insert(bases[5 + 3 * r] + 16 * j as u64, u64::from(UNWRITTEN));
        }
        for i in 0..2 * n {
            mem.entry(bases[4 + 3 * r] + 16 * i as u64).or_insert(0);
        }
    }
    // Run every publisher before draining the polls. Earlier probes use
    // the slot contents from before this exchange.
    let initial = mem.clone();
    let mut readers = Vec::new();
    for rank in checked.ranks() {
        let code = &rank.program().body;
        let cut = code
            .iter()
            .position(|s| {
                matches!(
                    s,
                    KernelStmt::Inst {
                        inst: KernelInst::LdAcquireSysGlobalU32 { .. },
                        ..
                    }
                )
            })
            .unwrap();
        let mut thread = Thread::default();
        thread.run(&code[..cut], mem, &initial, &delay);
        readers.push((thread, &code[cut..]));
    }
    for (mut thread, body) in readers {
        thread.run(body, mem, &initial, &delay);
        assert_eq!(thread.polls.len(), n - 1);
        assert!(thread.polls.values().all(|&n| n == 4));
    }
    (0..n)
        .map(|r| {
            (0..n)
                .map(|j| u16::try_from(mem[&(bases[5 + 3 * r] + 16 * j as u64)]).unwrap())
                .collect()
        })
        .collect()
}

#[test]
fn distributed_sums_match_the_real_sum_and_composed_shards() {
    for n in [2usize, 4, 8] {
        let mut ring = MailboxRing::new(layout(n as u32, TargetArch::Sm90a));
        let mut mem = Image::new();
        let mut x = vec![vec![0; n]; n];
        for (r, row) in x.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v = match j {
                    0 => 0x3f80,
                    1 => 0x8000,
                    2 => {
                        if r % 2 == 0 {
                            0x3f80
                        } else {
                            0xbf80
                        }
                    }
                    3 => 1,
                    _ => round_even(((r * 7 + j * 3) % 19) as f32 / 10.0 - 0.9),
                };
            }
        }
        for delay in 0..4 {
            let direct = run(&mut ring, &mut mem, Family::AllReduce, &x, |_| delay);
            let staged = run(&mut ring, &mut mem, Family::TwoShotAllReduce, &x, |_| delay);
            let mut shards = run(&mut ring, &mut mem, Family::ReduceScatter, &x, |_| delay);
            for (r, row) in shards.iter_mut().enumerate() {
                for (j, v) in row.iter_mut().enumerate() {
                    if j != r {
                        assert_eq!(*v, UNWRITTEN);
                        *v = 0;
                    }
                }
            }
            let joined = run(&mut ring, &mut mem, Family::AllGather, &shards, |_| delay);
            assert_eq!(staged, direct);
            assert_eq!(joined, direct);
            for row in direct {
                for (j, v) in row.into_iter().enumerate() {
                    let sum: f64 = x.iter().map(|a| f64::from(widen(a[j]))).sum();
                    let abs_error = (f64::from(widen(v)) - sum).abs();
                    assert!(abs_error <= (n * 4097) as f64 / 1_048_576.0);
                }
            }
        }
    }
}

#[test]
fn gather_preserves_extreme_finite_bits_and_closes_on_missed_delivery() {
    let mut ring = MailboxRing::new(layout(4, TargetArch::Sm120a));
    let mut mem = Image::new();
    let words = vec![0x8000, 0x0001, 0x7f7f, 0xff7f];
    let mut x = vec![vec![0; 4]; 4];
    for (i, &w) in words.iter().enumerate() {
        x[i][i] = w;
    }
    let gathered = run(&mut ring, &mut mem, Family::AllGather, &x, |_| 3);
    assert_eq!(gathered, vec![words; 4]);
    let missed = run(&mut ring, &mut mem, Family::AllGather, &x, |_| 4);
    assert_eq!(missed, vec![vec![UNWRITTEN; 4]; 4]);
}

#[test]
fn only_the_receiver_missing_a_sender_keeps_its_output_untouched() {
    let n = 8;
    let mut ring = MailboxRing::new(layout(n, TargetArch::Sm90a));
    let mut mem = Image::new();
    let x = vec![vec![0x3e00; n as usize]; n as usize];
    let expected = vec![0x3f80; n as usize];
    for _ in 0..13 {
        let result = run(&mut ring, &mut mem, Family::AllReduce, &x, |addr| {
            ((addr / 16 + addr / 4096) % 4) as u32
        });
        assert_eq!(result, vec![expected.clone(); n as usize]);
    }
    let receiver = 5;
    let sender = 3;
    let index = ring.next_epoch().slot * n + sender;
    let missed = ring.layout().addresses[4 + 3 * receiver] + 16 * u64::from(index);
    let result = run(&mut ring, &mut mem, Family::AllReduce, &x, |addr| {
        if addr == missed { 4 } else { 0 }
    });
    for (rank, row) in result.into_iter().enumerate() {
        if rank == receiver {
            assert_eq!(row, vec![UNWRITTEN; n as usize]);
        } else {
            assert_eq!(row, expected);
        }
    }
}
