use super::{CmpOp, Error, Pred, Reg32, Reg64, RegF32, Represents, Result, SpecialReg, Storage};
use std::marker::PhantomData;
use std::sync::{
    Arc,
    atomic::{AtomicU32, Ordering},
};
use verikernel_format::emit::MAX_STMT_DEPTH;
use verikernel_model::ir::{F32Operand, KernelInst, KernelProgram, KernelStmt, U32Operand};
use verimath::{Location, Port, Real, Reference};

type Owner<'k> = PhantomData<fn(&'k ()) -> &'k ()>;

/// A reusable destination in one virtual register bank of one kernel.
#[derive(Clone, Copy, Debug)]
pub struct Reg<'k, T> {
    id: u32,
    scope: u32,
    owner: Owner<'k>,
    kind: PhantomData<T>,
}

/// One static definition. Superseded definitions remain valid observations,
/// but cannot stand for operands read after the register was overwritten.
#[derive(Clone, Copy, Debug)]
pub struct Def<'k, T> {
    reg: Reg<'k, T>,
    write: Write,
    statement: Option<u32>,
}

impl<'k, T> Def<'k, T> {
    pub fn reg(self) -> Reg<'k, T> {
        self.reg
    }
}

/// A register value or an immediate word in the instruction's actual bank.
#[derive(Clone, Copy)]
pub enum Source<'k, T> {
    Def(Def<'k, T>),
    Bits(u32),
}

impl<'k, T> From<Def<'k, T>> for Source<'k, T> {
    fn from(value: Def<'k, T>) -> Self {
        Self::Def(value)
    }
}

impl<T> From<u32> for Source<'_, T> {
    fn from(bits: u32) -> Self {
        Self::Bits(bits)
    }
}

// Site numbers and physical registers can be reused after an aborted arm.
// Scope numbers are private to the builder and never rolled back.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Write {
    scope: u32,
    site: u32,
}

#[derive(Clone, Copy)]
struct Slot {
    scope: u32,
    latest: Option<Write>,
}

struct Bank<T> {
    count: u32,
    scope: u32,
    slots: Vec<Option<Slot>>,
    kind: PhantomData<T>,
}

impl<T: Copy> Bank<T> {
    fn new() -> Self {
        Self {
            count: 0,
            scope: 0,
            slots: Vec::new(),
            kind: PhantomData,
        }
    }

    fn arm(&self, scope: u32, previous: &Self) -> Self {
        Self {
            count: previous.count,
            scope,
            slots: self.slots.clone(),
            kind: PhantomData,
        }
    }

    fn join(&mut self, left: Self, right: Self) {
        self.count = right.count;
        for ((slot, a), b) in self.slots.iter_mut().zip(left.slots).zip(right.slots) {
            if let (Some(slot), Some(a), Some(b)) = (slot, a, b)
                && (slot.latest != a.latest || slot.latest != b.latest)
            {
                slot.latest = None;
            }
        }
    }

    fn allocate<'k>(&mut self) -> Result<Reg<'k, T>> {
        let id = self.count;
        if id >= 4096 {
            return Err(Error::Capacity);
        }
        self.count += 1;
        // Physical ids occupied by completed arms aren't visible declarations.
        self.slots.resize(id as usize, None);
        self.slots.push(Some(Slot {
            scope: self.scope,
            latest: None,
        }));
        Ok(Reg {
            id,
            scope: self.scope,
            owner: PhantomData,
            kind: PhantomData,
        })
    }

    fn slot(&self, reg: Reg<'_, T>) -> Result<Slot> {
        self.slots
            .get(reg.id as usize)
            .copied()
            .flatten()
            .filter(|slot| slot.scope == reg.scope)
            .ok_or(Error::OutOfScope)
    }

    fn current(&self, source: Def<'_, T>) -> Result<u32> {
        let latest = self.slot(source.reg)?.latest.ok_or(Error::OutOfScope)?;
        if latest.scope != source.write.scope {
            return Err(Error::OutOfScope);
        }
        if latest.site != source.write.site {
            return Err(Error::Superseded {
                definition: source.write.site,
                replacement: latest.site,
            });
        }
        Ok(source.reg.id)
    }

    fn define<'k>(
        &mut self,
        body: &mut Body,
        reg: Reg<'k, T>,
        inst: KernelInst,
    ) -> Result<Def<'k, T>> {
        let mut slot = self.slot(reg)?;
        let statement = (self.scope == 0).then_some(body.stmts.len() as u32);
        let write = Write {
            scope: self.scope,
            site: append(body, inst)?,
        };
        slot.latest = Some(write);
        self.slots[reg.id as usize] = Some(slot);
        Ok(Def {
            reg,
            write,
            statement,
        })
    }
}

#[derive(Default)]
struct Body {
    stmts: Vec<KernelStmt>,
    next: u32,
    depth: u32,
}

fn append(body: &mut Body, inst: KernelInst) -> Result<u32> {
    let site_id = body.next;
    body.next = site_id.checked_add(1).ok_or(Error::Capacity)?;
    body.stmts.push(KernelStmt::Inst { site_id, inst });
    Ok(site_id)
}

/// Build one suggestion without inserting an instruction or allocating a register.
pub struct Hint<'a, 'k> {
    result: Def<'k, RegF32>,
    observations: &'a mut Vec<Represents>,
    nested: &'a mut bool,
}

impl<'k> Hint<'_, 'k> {
    /// Suggest equality of the ideal result and one frozen math element.
    pub fn represents(self, value: Reference<'k, Real, 1>, [index]: [u32; 1]) {
        let Some(statement) = self.result.statement else {
            *self.nested = true;
            return;
        };
        self.observations.push(Represents {
            statement,
            result: RegF32 {
                id: self.result.reg.id,
            },
            value: value.id(),
            index,
        });
    }
}

/// Typed PTX with structured guards. Hints never mutate the physical body.
pub struct Kernel<'k> {
    owner: Owner<'k>,
    body: Body,
    scopes: Arc<AtomicU32>,
    nested_observation: bool,
    p: Bank<Pred>,
    f: Bank<RegF32>,
    r: Bank<Reg32>,
    rd: Bank<Reg64>,
    observations: Vec<Represents>,
}

impl<'k> Kernel<'k> {
    pub(super) fn new() -> Self {
        Self {
            owner: PhantomData,
            body: Body::default(),
            scopes: Arc::new(AtomicU32::new(1)),
            nested_observation: false,
            p: Bank::new(),
            f: Bank::new(),
            r: Bank::new(),
            rd: Bank::new(),
            observations: vec![],
        }
    }

    pub(super) fn finish(self) -> Result<(KernelProgram, Vec<Represents>)> {
        if self.nested_observation {
            return Err(Error::NestedObservation);
        }
        let program = KernelProgram {
            reg_p_count: self.p.count,
            reg_h_count: 0,
            reg_r_count: self.r.count,
            reg_rd_count: self.rd.count,
            reg_f_count: self.f.count,
            body: self.body.stmts,
        };
        Ok((program, self.observations))
    }

    /// Only top-level results have observation ordinals. Suggesting a
    /// relation for a nested result makes construction fail with `NestedObservation`.
    pub fn hint(&mut self, result: Def<'k, RegF32>) -> Hint<'_, 'k> {
        Hint {
            result,
            observations: &mut self.observations,
            nested: &mut self.nested_observation,
        }
    }

    pub fn pred(&mut self) -> Result<Reg<'k, Pred>> {
        self.p.allocate()
    }

    pub fn setp_u32(
        &mut self,
        dst: Reg<'k, Pred>,
        op: CmpOp,
        lhs: Def<'k, Reg32>,
        rhs: impl Into<Source<'k, Reg32>>,
    ) -> Result<Def<'k, Pred>> {
        let lhs_r = self.word_reg(lhs)?;
        let rhs_u32 = self.word(rhs.into())?;
        self.p.define(
            &mut self.body,
            dst,
            KernelInst::SetpU32 {
                dst_p: Pred { id: dst.id },
                op,
                lhs_r,
                rhs_u32,
            },
        )
    }

    fn arm(
        &self,
        previous: &Self,
        next: u32,
        author: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<Self> {
        let scope = self
            .scopes
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .map_err(|_| Error::Capacity)?;
        let mut arm = Self {
            owner: PhantomData,
            body: Body {
                stmts: vec![],
                next,
                depth: self.body.depth + 1,
            },
            scopes: Arc::clone(&self.scopes),
            nested_observation: false,
            p: self.p.arm(scope, &previous.p),
            r: self.r.arm(scope, &previous.r),
            rd: self.rd.arm(scope, &previous.rd),
            f: self.f.arm(scope, &previous.f),
            observations: vec![],
        };
        author(&mut arm)?;
        if arm.nested_observation {
            return Err(Error::NestedObservation);
        }
        Ok(arm)
    }

    /// Author both arms from the same incoming definitions. Local declarations
    /// stay local; write an incoming register again after the join if either
    /// arm changed it. A failed arm commits neither branch nor its hints.
    pub fn if_else(
        &mut self,
        cond: Def<'k, Pred>,
        then_arm: impl FnOnce(&mut Self) -> Result<()>,
        else_arm: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<()> {
        let cond = Pred {
            id: self.p.current(cond)?,
        };
        if self.body.depth >= MAX_STMT_DEPTH {
            return Err(Error::Capacity);
        }
        let site_id = self.body.next;
        let left = self.arm(
            self,
            site_id.checked_add(1).ok_or(Error::Capacity)?,
            then_arm,
        )?;
        let right = self.arm(&left, left.body.next, else_arm)?;
        self.p.join(left.p, right.p);
        self.r.join(left.r, right.r);
        self.rd.join(left.rd, right.rd);
        self.f.join(left.f, right.f);
        self.observations.extend(left.observations);
        self.observations.extend(right.observations);
        self.body.next = right.body.next;
        self.body.stmts.push(KernelStmt::If {
            site_id,
            cond,
            then_body: left.body.stmts,
            else_body: right.body.stmts,
        });
        Ok(())
    }
    pub fn r(&mut self) -> Result<Reg<'k, Reg32>> {
        self.r.allocate()
    }
    pub fn rd(&mut self) -> Result<Reg<'k, Reg64>> {
        self.rd.allocate()
    }
    pub fn f32(&mut self) -> Result<Reg<'k, RegF32>> {
        self.f.allocate()
    }

    fn word_reg(&self, src: Def<'k, Reg32>) -> Result<Reg32> {
        Ok(Reg32 {
            id: self.r.current(src)?,
        })
    }
    fn word(&self, src: Source<'k, Reg32>) -> Result<U32Operand> {
        Ok(match src {
            Source::Bits(val) => U32Operand::Imm { val },
            Source::Def(val) => U32Operand::Reg {
                reg: self.word_reg(val)?,
            },
        })
    }
    fn single(&self, src: Source<'k, RegF32>) -> Result<F32Operand> {
        Ok(match src {
            Source::Bits(bits) => F32Operand::Bits { bits },
            Source::Def(val) => F32Operand::Reg {
                reg: RegF32 {
                    id: self.f.current(val)?,
                },
            },
        })
    }

    pub fn ld_param_u64<A>(
        &mut self,
        dst: Reg<'k, Reg64>,
        port: Port<'k, A, Real, 1>,
    ) -> Result<Def<'k, Reg64>> {
        if port.storage() != Storage::F32 {
            return Err(Error::NotF32(port.storage()));
        }
        let Location::Buffer(param_id) = port.location() else {
            return Err(Error::ScalarParameters);
        };
        self.rd.define(
            &mut self.body,
            dst,
            KernelInst::LoadParamU64 {
                dst_rd: Reg64 { id: dst.id },
                param_id,
            },
        )
    }

    pub fn read_special(&mut self, dst: Reg<'k, Reg32>, reg: SpecialReg) -> Result<Def<'k, Reg32>> {
        self.r.define(
            &mut self.body,
            dst,
            KernelInst::ReadSpecial {
                dst_r: Reg32 { id: dst.id },
                reg,
            },
        )
    }
    pub fn mov_u32(
        &mut self,
        dst: Reg<'k, Reg32>,
        src: impl Into<Source<'k, Reg32>>,
    ) -> Result<Def<'k, Reg32>> {
        let src_u32 = self.word(src.into())?;
        self.r.define(
            &mut self.body,
            dst,
            KernelInst::MovU32 {
                dst_r: Reg32 { id: dst.id },
                src_u32,
            },
        )
    }
    pub fn add_u32(
        &mut self,
        dst: Reg<'k, Reg32>,
        a: Def<'k, Reg32>,
        b: impl Into<Source<'k, Reg32>>,
    ) -> Result<Def<'k, Reg32>> {
        let lhs_r = self.word_reg(a)?;
        let rhs_u32 = self.word(b.into())?;
        self.r.define(
            &mut self.body,
            dst,
            KernelInst::AddU32 {
                dst_r: Reg32 { id: dst.id },
                lhs_r,
                rhs_u32,
            },
        )
    }
    pub fn sub_u32(
        &mut self,
        dst: Reg<'k, Reg32>,
        a: Def<'k, Reg32>,
        b: impl Into<Source<'k, Reg32>>,
    ) -> Result<Def<'k, Reg32>> {
        let lhs_r = self.word_reg(a)?;
        let rhs_u32 = self.word(b.into())?;
        self.r.define(
            &mut self.body,
            dst,
            KernelInst::SubU32 {
                dst_r: Reg32 { id: dst.id },
                lhs_r,
                rhs_u32,
            },
        )
    }
    pub fn mul_lo_u32(
        &mut self,
        dst: Reg<'k, Reg32>,
        a: Def<'k, Reg32>,
        b: impl Into<Source<'k, Reg32>>,
    ) -> Result<Def<'k, Reg32>> {
        let lhs_r = self.word_reg(a)?;
        let rhs_u32 = self.word(b.into())?;
        self.r.define(
            &mut self.body,
            dst,
            KernelInst::MulLoU32 {
                dst_r: Reg32 { id: dst.id },
                lhs_r,
                rhs_u32,
            },
        )
    }
    pub fn mad_lo_u32(
        &mut self,
        dst: Reg<'k, Reg32>,
        a: Def<'k, Reg32>,
        b: impl Into<Source<'k, Reg32>>,
        c: Def<'k, Reg32>,
    ) -> Result<Def<'k, Reg32>> {
        let a_r = self.word_reg(a)?;
        let b_u32 = self.word(b.into())?;
        let c_r = self.word_reg(c)?;
        self.r.define(
            &mut self.body,
            dst,
            KernelInst::MadLoU32 {
                dst_r: Reg32 { id: dst.id },
                a_r,
                b_u32,
                c_r,
            },
        )
    }
    pub fn mul_wide_u32(
        &mut self,
        dst: Reg<'k, Reg64>,
        a: Def<'k, Reg32>,
        b: impl Into<Source<'k, Reg32>>,
    ) -> Result<Def<'k, Reg64>> {
        let lhs_r = self.word_reg(a)?;
        let rhs_u32 = self.word(b.into())?;
        self.rd.define(
            &mut self.body,
            dst,
            KernelInst::MulWideU32 {
                dst_rd: Reg64 { id: dst.id },
                lhs_r,
                rhs_u32,
            },
        )
    }
    pub fn add_u64(
        &mut self,
        dst: Reg<'k, Reg64>,
        a: Def<'k, Reg64>,
        b: Def<'k, Reg64>,
    ) -> Result<Def<'k, Reg64>> {
        let lhs_rd = Reg64 {
            id: self.rd.current(a)?,
        };
        let rhs_rd = Reg64 {
            id: self.rd.current(b)?,
        };
        self.rd.define(
            &mut self.body,
            dst,
            KernelInst::AddU64 {
                dst_rd: Reg64 { id: dst.id },
                lhs_rd,
                rhs_rd,
            },
        )
    }
    pub fn add_u64_imm(
        &mut self,
        dst: Reg<'k, Reg64>,
        a: Def<'k, Reg64>,
        imm64: u64,
    ) -> Result<Def<'k, Reg64>> {
        let lhs_rd = Reg64 {
            id: self.rd.current(a)?,
        };
        self.rd.define(
            &mut self.body,
            dst,
            KernelInst::AddU64Imm {
                dst_rd: Reg64 { id: dst.id },
                lhs_rd,
                imm64,
            },
        )
    }
    pub fn ld_global_f32(
        &mut self,
        dst: Reg<'k, RegF32>,
        addr: Def<'k, Reg64>,
    ) -> Result<Def<'k, RegF32>> {
        let addr_rd = Reg64 {
            id: self.rd.current(addr)?,
        };
        self.f.define(
            &mut self.body,
            dst,
            KernelInst::LdGlobalF32 {
                dst_f: RegF32 { id: dst.id },
                addr_rd,
            },
        )
    }
    pub fn st_global_f32(&mut self, addr: Def<'k, Reg64>, value: Def<'k, RegF32>) -> Result<()> {
        let addr_rd = Reg64 {
            id: self.rd.current(addr)?,
        };
        let val_f = RegF32 {
            id: self.f.current(value)?,
        };
        append(&mut self.body, KernelInst::StGlobalF32 { addr_rd, val_f })?;
        Ok(())
    }
    pub fn mov_f32(
        &mut self,
        dst: Reg<'k, RegF32>,
        src: impl Into<Source<'k, RegF32>>,
    ) -> Result<Def<'k, RegF32>> {
        let src_f32 = self.single(src.into())?;
        self.f.define(
            &mut self.body,
            dst,
            KernelInst::MovF32 {
                dst_f: RegF32 { id: dst.id },
                src_f32,
            },
        )
    }
    pub fn fma_rn_f32(
        &mut self,
        dst: Reg<'k, RegF32>,
        a: Def<'k, RegF32>,
        b: Def<'k, RegF32>,
        c: Def<'k, RegF32>,
    ) -> Result<Def<'k, RegF32>> {
        let a_f = RegF32 {
            id: self.f.current(a)?,
        };
        let b_f = RegF32 {
            id: self.f.current(b)?,
        };
        let c_f = RegF32 {
            id: self.f.current(c)?,
        };
        self.f.define(
            &mut self.body,
            dst,
            KernelInst::FmaRnF32 {
                dst_f: RegF32 { id: dst.id },
                a_f,
                b_f,
                c_f,
            },
        )
    }
    pub fn add_rn_f32(
        &mut self,
        dst: Reg<'k, RegF32>,
        a: Def<'k, RegF32>,
        b: impl Into<Source<'k, RegF32>>,
    ) -> Result<Def<'k, RegF32>> {
        let lhs_f = RegF32 {
            id: self.f.current(a)?,
        };
        let rhs_f32 = self.single(b.into())?;
        self.f.define(
            &mut self.body,
            dst,
            KernelInst::AddRnF32 {
                dst_f: RegF32 { id: dst.id },
                lhs_f,
                rhs_f32,
            },
        )
    }
    pub fn sub_rn_f32(
        &mut self,
        dst: Reg<'k, RegF32>,
        a: Def<'k, RegF32>,
        b: Def<'k, RegF32>,
    ) -> Result<Def<'k, RegF32>> {
        let lhs_f = RegF32 {
            id: self.f.current(a)?,
        };
        let rhs_f = RegF32 {
            id: self.f.current(b)?,
        };
        self.f.define(
            &mut self.body,
            dst,
            KernelInst::SubRnF32 {
                dst_f: RegF32 { id: dst.id },
                lhs_f,
                rhs_f,
            },
        )
    }
    pub fn mul_rn_f32(
        &mut self,
        dst: Reg<'k, RegF32>,
        a: Def<'k, RegF32>,
        b: impl Into<Source<'k, RegF32>>,
    ) -> Result<Def<'k, RegF32>> {
        let lhs_f = RegF32 {
            id: self.f.current(a)?,
        };
        let rhs_f32 = self.single(b.into())?;
        self.f.define(
            &mut self.body,
            dst,
            KernelInst::MulRnF32 {
                dst_f: RegF32 { id: dst.id },
                lhs_f,
                rhs_f32,
            },
        )
    }
}
