use super::{Error, Reg32, Reg64, RegF32, Represents, Result, SpecialReg, Storage};
use std::marker::PhantomData;
use verikernel_model::ir::{F32Operand, KernelInst, KernelProgram, KernelStmt, U32Operand};
use verimath::{Location, Port, Real, Reference};

type Owner<'k> = PhantomData<fn(&'k ()) -> &'k ()>;

/// A reusable destination in one virtual register bank of one kernel.
#[derive(Clone, Copy, Debug)]
pub struct Reg<'k, T> {
    id: u32,
    owner: Owner<'k>,
    kind: PhantomData<T>,
}

/// One static definition. Superseded definitions remain valid observations,
/// but cannot stand for operands read after the register was overwritten.
#[derive(Clone, Copy, Debug)]
pub struct Def<'k, T> {
    reg: Reg<'k, T>,
    statement: u32,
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

struct Bank<T> {
    latest: Vec<Option<u32>>,
    kind: PhantomData<T>,
}

impl<T: Copy> Bank<T> {
    fn new() -> Self {
        Self {
            latest: Vec::new(),
            kind: PhantomData,
        }
    }

    fn allocate<'k>(&mut self) -> Result<Reg<'k, T>> {
        let id = u32::try_from(self.latest.len()).map_err(|_| Error::Capacity)?;
        if id >= 4096 {
            return Err(Error::Capacity);
        }
        self.latest.push(None);
        Ok(Reg {
            id,
            owner: PhantomData,
            kind: PhantomData,
        })
    }

    fn current(&self, source: Def<'_, T>) -> Result<u32> {
        // Def is constructed only after writing this very slot. Registers are
        // never deallocated, and the invariant owner lifetime prevents mixing.
        let id = source.reg.id;
        if let Some(replacement) = self.latest[id as usize]
            && replacement != source.statement
        {
            return Err(Error::Superseded {
                definition: source.statement,
                replacement,
            });
        }
        Ok(id)
    }

    fn define<'k>(
        &mut self,
        body: &mut Vec<KernelStmt>,
        reg: Reg<'k, T>,
        inst: KernelInst,
    ) -> Result<Def<'k, T>> {
        let statement = append(body, inst)?;
        self.latest[reg.id as usize] = Some(statement);
        Ok(Def { reg, statement })
    }
}

fn append(body: &mut Vec<KernelStmt>, inst: KernelInst) -> Result<u32> {
    let site_id = u32::try_from(body.len()).map_err(|_| Error::Capacity)?;
    body.push(KernelStmt::Inst { site_id, inst });
    Ok(site_id)
}

/// Build one suggestion without inserting an instruction or allocating a register.
pub struct Hint<'a, 'k> {
    result: Def<'k, RegF32>,
    observations: &'a mut Vec<Represents>,
}

impl<'k> Hint<'_, 'k> {
    /// Suggest equality of the ideal result and one frozen math element.
    pub fn represents(self, value: Reference<'k, Real, 1>, [index]: [u32; 1]) {
        self.observations.push(Represents {
            statement: self.result.statement,
            result: RegF32 {
                id: self.result.reg.id,
            },
            value: value.id(),
            index,
        });
    }
}

/// Straight-line typed PTX. Only instructions mutate the physical body.
pub struct Kernel<'k> {
    owner: Owner<'k>,
    body: Vec<KernelStmt>,
    f: Bank<RegF32>,
    r: Bank<Reg32>,
    rd: Bank<Reg64>,
    observations: Vec<Represents>,
}

impl<'k> Kernel<'k> {
    pub(super) fn new() -> Self {
        Self {
            owner: PhantomData,
            body: vec![],
            f: Bank::new(),
            r: Bank::new(),
            rd: Bank::new(),
            observations: vec![],
        }
    }

    pub(super) fn finish(self) -> (KernelProgram, Vec<Represents>) {
        let program = KernelProgram {
            reg_p_count: 0,
            reg_h_count: 0,
            reg_r_count: self.r.latest.len() as u32,
            reg_rd_count: self.rd.latest.len() as u32,
            reg_f_count: self.f.latest.len() as u32,
            body: self.body,
        };
        (program, self.observations)
    }

    pub fn hint(&mut self, result: Def<'k, RegF32>) -> Hint<'_, 'k> {
        Hint {
            result,
            observations: &mut self.observations,
        }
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
