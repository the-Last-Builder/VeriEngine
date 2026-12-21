//! Integer word transfers, system-scope mailbox accesses, the approximate
//! reciprocal square root and peer pointer table parameters.
use super::{Def, Kernel, Reg, append};
use crate::{Error, Reg32, Reg64, RegF32, Result, parameter};
use verikernel_model::ir::KernelInst;
use verikernel_model::launch::{CoreParamDecl, CoreParamKind};
use verimath::{Location, Port};

impl<'k> Kernel<'k> {
    fn address(&self, addr: Def<'k, Reg64>) -> Result<Reg64> {
        Ok(Reg64 {
            id: self.rd.current(addr)?,
        })
    }

    fn check_peer_table(&self, rank_count: u32) -> Result<()> {
        if self.body.scope != 0 {
            return Err(Error::NestedParamDeclaration);
        }
        if rank_count == 0 {
            return Err(Error::InvalidRankCount(rank_count));
        }
        Ok(())
    }

    fn load_peer_table(
        &mut self,
        dst: Reg<'k, Reg64>,
        decl: CoreParamDecl,
    ) -> Result<Def<'k, Reg64>> {
        self.rd.writable(dst, &self.body)?;
        let param_id = decl.param_id;
        self.launch.params.push(decl);
        self.rd.define(
            &mut self.body,
            dst,
            KernelInst::LoadParamU64 {
                dst_rd: Reg64 { id: dst.id },
                param_id,
            },
        )
    }

    /// Load a 32-bit unsigned word from global memory (`ld.global.u32`).
    pub fn ld_global_u32(
        &mut self,
        dst: Reg<'k, Reg32>,
        addr: Def<'k, Reg64>,
    ) -> Result<Def<'k, Reg32>> {
        let addr_rd = self.address(addr)?;
        self.r.define(
            &mut self.body,
            dst,
            KernelInst::LdGlobalU32 {
                dst_r: Reg32 { id: dst.id },
                addr_rd,
            },
        )
    }

    /// Store a 32-bit unsigned word to global memory (`st.global.u32`).
    pub fn st_global_u32(&mut self, addr: Def<'k, Reg64>, value: Def<'k, Reg32>) -> Result<()> {
        let addr_rd = self.address(addr)?;
        let val_r = self.word_reg(value)?;
        append(&mut self.body, KernelInst::StGlobalU32 { addr_rd, val_r })?;
        Ok(())
    }

    /// Load a 64-bit unsigned word, such as one peer base address, from
    /// global memory (`ld.global.u64`).
    pub fn ld_global_u64(
        &mut self,
        dst: Reg<'k, Reg64>,
        addr: Def<'k, Reg64>,
    ) -> Result<Def<'k, Reg64>> {
        let addr_rd = self.address(addr)?;
        self.rd.define(
            &mut self.body,
            dst,
            KernelInst::LdGlobalU64 {
                dst_rd: Reg64 { id: dst.id },
                addr_rd,
            },
        )
    }

    /// Perform one system-scope acquire load of a 32-bit mailbox word
    /// (`ld.acquire.sys.global.u32`). It neither polls nor waits for a value.
    pub fn ld_acquire_sys_global_u32(
        &mut self,
        dst: Reg<'k, Reg32>,
        addr: Def<'k, Reg64>,
    ) -> Result<Def<'k, Reg32>> {
        let addr_rd = self.address(addr)?;
        self.r.define(
            &mut self.body,
            dst,
            KernelInst::LdAcquireSysGlobalU32 {
                dst_r: Reg32 { id: dst.id },
                addr_rd,
            },
        )
    }

    /// Perform one system-scope release store of a 32-bit mailbox word
    /// (`st.release.sys.global.u32`).
    pub fn st_release_sys_global_u32(
        &mut self,
        addr: Def<'k, Reg64>,
        value: Def<'k, Reg32>,
    ) -> Result<()> {
        let addr_rd = self.address(addr)?;
        let val_r = self.word_reg(value)?;
        append(
            &mut self.body,
            KernelInst::StReleaseSysGlobalU32 { addr_rd, val_r },
        )?;
        Ok(())
    }

    /// Approximate the reciprocal square root with `rsqrt.approx.ftz.f32`.
    pub fn rsqrt_approx_ftz_f32(
        &mut self,
        dst: Reg<'k, RegF32>,
        src: Def<'k, RegF32>,
    ) -> Result<Def<'k, RegF32>> {
        let src_f = self.float_reg(src)?;
        self.f.define(
            &mut self.body,
            dst,
            KernelInst::RsqrtApproxFtzF32 {
                dst_f: RegF32 { id: dst.id },
                src_f,
            },
        )
    }

    /// Append a `.u64` peer pointer table parameter after the ordinary
    /// arguments and load its address. The table holds `rank_count`
    /// little-endian 64-bit base addresses of symmetric copies of the
    /// buffer behind `port`; it is not that buffer.
    ///
    /// ```compile_fail
    /// use verikernel::Kernel;
    /// use verimath::{Input, Port, Real};
    /// fn foreign<'a, 'b>(k: &mut Kernel<'a>, p: Port<'b, Input, Real, 1>) {
    ///     let rd = k.rd().unwrap();
    ///     k.peer_ptr_table(rd, p, 2).unwrap();
    /// }
    /// ```
    pub fn peer_ptr_table<A, D, const R: usize>(
        &mut self,
        dst: Reg<'k, Reg64>,
        port: Port<'k, A, D, R>,
        rank_count: u32,
    ) -> Result<Def<'k, Reg64>> {
        self.check_peer_table(rank_count)?;
        let Location::Buffer(buf_id) = port.location() else {
            return Err(Error::ScalarParameters);
        };
        let param_id = u32::try_from(self.launch.params.len()).map_err(|_| Error::Capacity)?;
        let decl = parameter(
            &self.launch.entry_name,
            param_id,
            CoreParamKind::PeerPtrTable { buf_id, rank_count },
        );
        self.load_peer_table(dst, decl)
    }

    /// Declare and load a named peer pointer table parameter in a standalone
    /// `build_unverified` kernel opening. Rejected in `OpSpec`-bound `build`.
    pub fn param_peer_ptr_table(
        &mut self,
        dst: Reg<'k, Reg64>,
        name: &str,
        rank_count: u32,
    ) -> Result<Def<'k, Reg64>> {
        if self.op_bound {
            return Err(Error::OpBoundAbi);
        }
        self.check_peer_table(rank_count)?;
        let name = self.check_standalone_param_name(name)?;
        let param_id = u32::try_from(self.launch.params.len()).map_err(|_| Error::Capacity)?;
        let decl = CoreParamDecl {
            param_id,
            name,
            kind: CoreParamKind::PeerPtrTable {
                buf_id: param_id,
                rank_count,
            },
        };
        self.load_peer_table(dst, decl)
    }
}
