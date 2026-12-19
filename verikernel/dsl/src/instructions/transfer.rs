use super::{Def, Kernel, Owner, Reg, SharedB8, Source, append};
use crate::{Error, Pred, Reg32, Reg64, Result, SwizzleKind, parameter};
use std::marker::PhantomData;
use std::sync::Arc;
use verikernel_model::ir::{KernelInst, MbarTarget, ParityOperand};
use verikernel_model::launch::{CoreParamDecl, CoreParamKind, CoreTensorMapDecl};
use verimath::{Location, Port};

/// A by-value tensor-map parameter, distinct from its backing buffer pointer.
///
/// ```compile_fail
/// use verikernel::{Kernel, TensorMap};
/// fn foreign<'a, 'b>(k: &mut Kernel<'a>, map: TensorMap<'b, 2>) -> verikernel::Result<()> {
///     let rd = k.rd()?;
///     k.ld_param_tensor_map(rd, map)?;
///     Ok(())
/// }
/// ```
#[derive(Clone, Copy, Debug)]
pub struct TensorMap<'k, const R: usize> {
    param_id: u32,
    map_id: u32,
    owner: Owner<'k>,
}

/// The specific definition produced by `cvta.param.u64`, with its map identity.
/// An ordinary pointer or a different coordinate arity cannot stand in for it.
///
/// ```compile_fail
/// use verikernel::{Def, Kernel, Reg32, TensorDescriptor};
/// fn foreign<'a, 'b>(k: &mut Kernel<'a>, d: TensorDescriptor<'b, 2>, r: Def<'a, Reg32>) {
///     k.tma_load_g2s(r, d, [r, r], r).unwrap();
/// }
/// ```
/// ```compile_fail,E0308
/// use verikernel::{Def, Kernel, Reg32, Reg64};
/// fn erased<'k>(k: &mut Kernel<'k>, ptr: Def<'k, Reg64>, r: Def<'k, Reg32>) {
///     k.tma_store_s2g(ptr, [r, r], r).unwrap();
/// }
/// ```
/// ```compile_fail,E0308
/// use verikernel::{Def, Kernel, Reg32, TensorDescriptor};
/// fn rank<'k>(k: &mut Kernel<'k>, desc: TensorDescriptor<'k, 2>, r: Def<'k, Reg32>) {
///     k.tma_store_s2g(desc, [r], r).unwrap();
/// }
/// ```
#[derive(Clone, Copy, Debug)]
pub struct TensorDescriptor<'k, const R: usize> {
    map_id: u32,
    address: Def<'k, Reg64>,
}

/// The base of a static shared region or a computed shared address.
#[derive(Clone, Copy, Debug)]
pub enum Mbarrier<'k> {
    /// Base address of a declared static shared-memory region.
    Static(SharedB8<'k>),
    /// Computed 32-bit CTA shared-memory address register.
    Indirect(Def<'k, Reg32>),
}

impl<'k> From<SharedB8<'k>> for Mbarrier<'k> {
    fn from(region: SharedB8<'k>) -> Self {
        Self::Static(region)
    }
}

impl<'k> From<Def<'k, Reg32>> for Mbarrier<'k> {
    fn from(address: Def<'k, Reg32>) -> Self {
        Self::Indirect(address)
    }
}

impl<'k> Kernel<'k> {
    /// Append a tensor-map parameter after the ordinary arguments. Axis order is
    /// descriptor order. This checks field ranges, not layout, alignment, bounds
    /// or whether a particular hardware descriptor can realize the requested tile.
    ///
    /// ```compile_fail
    /// use verikernel::{Kernel, SwizzleKind};
    /// use verimath::{Input, Port, Real};
    /// fn foreign<'a, 'b>(k: &mut Kernel<'a>, p: Port<'b, Input, Real, 2>) {
    ///     k.tensor_map(p, [8, 8], [1, 1], SwizzleKind::Linear, true).unwrap();
    /// }
    /// ```
    pub fn tensor_map<A, D, const R: usize>(
        &mut self,
        port: Port<'k, A, D, R>,
        box_dims: [u32; R],
        elem_strides: [u32; R],
        swizzle: SwizzleKind,
        oob_zero: bool,
    ) -> Result<TensorMap<'k, R>> {
        if self.body.scope != 0 {
            return Err(Error::NestedTensorMapDeclaration);
        }
        let Location::Buffer(buf_id) = port.location() else {
            return Err(Error::ScalarParameters);
        };
        if !(1..=5).contains(&R)
            || box_dims.iter().any(|n| !(1..=256).contains(n))
            || elem_strides.iter().any(|s| !(1..=8).contains(s))
        {
            return Err(Error::InvalidTensorMapShape);
        }
        let launch = &mut self.launch;
        let param_id = u32::try_from(launch.params.len()).map_err(|_| Error::Capacity)?;
        let map_id = launch.tensor_maps.len() as u32;
        launch.tensor_maps.push(CoreTensorMapDecl {
            map_id,
            buf_id,
            box_dims: box_dims.into(),
            elem_strides: elem_strides.into(),
            swizzle,
            oob_zero,
        });
        launch.params.push(parameter(
            &launch.entry_name,
            param_id,
            CoreParamKind::TensorMap { map_id },
        ));
        Ok(TensorMap {
            param_id,
            map_id,
            owner: PhantomData,
        })
    }

    /// Declare a 2D unit-stride swizzled TMA tensor-map parameter.
    pub fn tensor_map_2d<A, D>(
        &mut self,
        port: Port<'k, A, D, 2>,
        box_dims: [u32; 2],
        swizzle: SwizzleKind,
        oob_zero: bool,
    ) -> Result<TensorMap<'k, 2>> {
        self.tensor_map(port, box_dims, [1, 1], swizzle, oob_zero)
    }

    /// Declare a named by-value TMA tensor-map parameter in a standalone
    /// `build_unverified` kernel opening. Rejected in `OpSpec`-bound `build`.
    pub fn param_tensor_map<const R: usize>(
        &mut self,
        name: &str,
        box_dims: [u32; R],
        elem_strides: [u32; R],
        swizzle: SwizzleKind,
        oob_zero: bool,
    ) -> Result<TensorMap<'k, R>> {
        if self.op_bound {
            return Err(Error::OpBoundAbi);
        }
        if self.body.scope != 0 {
            return Err(Error::NestedTensorMapDeclaration);
        }
        if !(1..=5).contains(&R)
            || box_dims.iter().any(|n| !(1..=256).contains(n))
            || elem_strides.iter().any(|s| !(1..=8).contains(s))
        {
            return Err(Error::InvalidTensorMapShape);
        }
        let sym = self.check_standalone_param_name(name)?;
        let launch = &mut self.launch;
        let param_id = u32::try_from(launch.params.len()).map_err(|_| Error::Capacity)?;
        let map_id = launch.tensor_maps.len() as u32;
        launch.tensor_maps.push(CoreTensorMapDecl {
            map_id,
            buf_id: param_id,
            box_dims: box_dims.into(),
            elem_strides: elem_strides.into(),
            swizzle,
            oob_zero,
        });
        launch.params.push(CoreParamDecl {
            param_id,
            name: sym,
            kind: CoreParamKind::TensorMap { map_id },
        });
        Ok(TensorMap {
            param_id,
            map_id,
            owner: PhantomData,
        })
    }

    /// Materialize the address of the descriptor parameter, not its first word.
    pub fn ld_param_tensor_map<const R: usize>(
        &mut self,
        dst: Reg<'k, Reg64>,
        map: TensorMap<'k, R>,
    ) -> Result<TensorDescriptor<'k, R>> {
        let address = self.rd.define(
            &mut self.body,
            dst,
            KernelInst::LoadParamTensorMap {
                dst_rd: Reg64 { id: dst.id },
                param_id: map.param_id,
            },
        )?;
        Ok(TensorDescriptor {
            map_id: map.map_id,
            address,
        })
    }

    fn mbar_target(&self, target: Mbarrier<'k>) -> Result<MbarTarget> {
        Ok(match target {
            Mbarrier::Static(region) => {
                if self.launch.shared_regions[region.id as usize].count < 8 {
                    return Err(Error::ShortBarrierRegion);
                }
                MbarTarget::StaticRegion {
                    region_id: region.id,
                }
            }
            Mbarrier::Indirect(addr) => MbarTarget::AddrReg {
                addr: self.word_reg(addr)?,
            },
        })
    }

    fn coordinates<const R: usize>(&self, coords: [Def<'k, Reg32>; R]) -> Result<Arc<Vec<Reg32>>> {
        let mut regs = [Reg32 { id: 0 }; R];
        for (dst, src) in regs.iter_mut().zip(coords) {
            *dst = self.word_reg(src)?;
        }
        Ok(Arc::new(regs.into()))
    }

    /// Issue a TMA global-to-shared bulk tensor copy (`cp.async.bulk.tensor`).
    pub fn tma_load_g2s<const R: usize>(
        &mut self,
        dst: Def<'k, Reg32>,
        desc: TensorDescriptor<'k, R>,
        coords: [Def<'k, Reg32>; R],
        barrier: impl Into<Mbarrier<'k>>,
    ) -> Result<()> {
        let inst = KernelInst::TmaLoadG2S {
            map_id: desc.map_id,
            desc_rd: Reg64 {
                id: self.rd.current(desc.address)?,
            },
            dst_smem: self.word_reg(dst)?,
            mbar: self.mbar_target(barrier.into())?,
            coords: self.coordinates(coords)?,
        };
        append(&mut self.body, inst)?;
        Ok(())
    }

    /// Issue a TMA shared-to-global bulk tensor store (`cp.async.bulk.tensor`).
    pub fn tma_store_s2g<const R: usize>(
        &mut self,
        desc: TensorDescriptor<'k, R>,
        coords: [Def<'k, Reg32>; R],
        src: Def<'k, Reg32>,
    ) -> Result<()> {
        let inst = KernelInst::TmaStoreS2G {
            map_id: desc.map_id,
            desc_rd: Reg64 {
                id: self.rd.current(desc.address)?,
            },
            src_smem: self.word_reg(src)?,
            coords: self.coordinates(coords)?,
        };
        append(&mut self.body, inst)?;
        Ok(())
    }

    /// Commit prior bulk async shared-to-global stores (`cp.async.bulk.commit_group`).
    pub fn bulk_commit_group(&mut self) -> Result<()> {
        append(&mut self.body, KernelInst::BulkCommitGroup)?;
        Ok(())
    }

    fn bulk_wait(&mut self, max_pending: u32, read_only: bool) -> Result<()> {
        if max_pending > 7 {
            return Err(Error::InvalidBulkPending(max_pending));
        }
        append(
            &mut self.body,
            KernelInst::BulkWaitGroup {
                max_pending,
                read_only,
            },
        )?;
        Ok(())
    }

    /// Wait until at most `max_pending` committed bulk async groups remain.
    pub fn bulk_wait_group(&mut self, max_pending: u32) -> Result<()> {
        self.bulk_wait(max_pending, false)
    }

    /// Wait only for source reads, not completion of destination writes.
    pub fn bulk_wait_group_read(&mut self, max_pending: u32) -> Result<()> {
        self.bulk_wait(max_pending, true)
    }

    /// Initialize an `mbarrier` object with `expected_arrivals`.
    pub fn mbarrier_init(
        &mut self,
        target: impl Into<Mbarrier<'k>>,
        expected_arrivals: u32,
    ) -> Result<()> {
        if !(1..1 << 20).contains(&expected_arrivals) {
            return Err(Error::InvalidArrivalCount(expected_arrivals));
        }
        let target = self.mbar_target(target.into())?;
        append(
            &mut self.body,
            KernelInst::MbarrierInit {
                target,
                expected_arrivals,
            },
        )?;
        Ok(())
    }

    /// Release initialized `mbarrier` state across the cluster (`fence.mbarrier_init.release.cluster`).
    pub fn fence_mbarrier_init_release_cluster(&mut self) -> Result<()> {
        append(&mut self.body, KernelInst::FenceMbarrierInitReleaseCluster)?;
        Ok(())
    }

    /// Arrive at an `mbarrier` while funding `tx_bytes` of expected async transfer bytes.
    pub fn mbarrier_arrive_expect_tx(
        &mut self,
        target: impl Into<Mbarrier<'k>>,
        tx_bytes: u32,
    ) -> Result<()> {
        if tx_bytes >= 1 << 20 {
            return Err(Error::InvalidTransactionSize(tx_bytes));
        }
        let target = self.mbar_target(target.into())?;
        append(
            &mut self.body,
            KernelInst::MbarrierArriveExpectTx { target, tx_bytes },
        )?;
        Ok(())
    }

    /// Signal a single thread arrival on an `mbarrier` (`mbarrier.arrive`).
    pub fn mbarrier_arrive(&mut self, target: impl Into<Mbarrier<'k>>) -> Result<()> {
        let target = self.mbar_target(target.into())?;
        append(&mut self.body, KernelInst::MbarrierArrive { target })?;
        Ok(())
    }

    /// Lowering retries `try_wait.parity` until the returned predicate is true.
    pub fn mbarrier_wait_parity(
        &mut self,
        dst: Reg<'k, Pred>,
        target: impl Into<Mbarrier<'k>>,
        parity: impl Into<Source<'k, Reg32>>,
    ) -> Result<Def<'k, Pred>> {
        let target = self.mbar_target(target.into())?;
        let parity = match parity.into() {
            Source::Bits(val @ 0..=1) => ParityOperand::Imm { val },
            Source::Bits(val) => return Err(Error::InvalidParity(val)),
            Source::Def(src) => ParityOperand::Reg {
                reg: self.word_reg(src)?,
            },
        };
        self.p.define(
            &mut self.body,
            dst,
            KernelInst::MbarrierWaitParity {
                target,
                parity,
                pred: Pred { id: dst.id },
            },
        )
    }
}
