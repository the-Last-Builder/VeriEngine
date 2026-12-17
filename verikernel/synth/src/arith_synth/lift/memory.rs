use super::*;
use crate::ptx::{
    self, MmaDescriptor,
    ast::{ptx_elem_bytes, ptx_vec_len},
};

struct Global {
    buf_id: u32,
    coords: Vec<LinearExpr>,
    flat_index: Option<LinearExpr>,
    width_elems: u32,
    addr_width: AddrWidth,
}

impl Lifter<'_> {
    fn address(&self, env: &Env, op: &Operand) -> Result<Value, String> {
        let Operand::Mem { base, offset } = op else {
            return Err("expected memory operand".into());
        };
        let mut address = self.value(env, &Operand::Reg(base.clone()))?;
        if address.swizzle != SwizzleKind::Linear && *offset != 0 {
            return Err("displacement after shared swizzle".into());
        }
        address.expr = checked(add(&address.expr, &constant(*offset)))?;
        Ok(address)
    }

    // Remove full row strides first so an affine column such as tid.x stays
    // visible to replay. Euclidean decomposition handles a carry across axes.
    fn coordinates(
        &mut self,
        mut position: LinearExpr,
        row: Option<LinearExpr>,
        dims: &[LinearExpr],
    ) -> Result<Vec<LinearExpr>, String> {
        let mut coords = vec![];
        let Some((_, axes)) = dims.split_last() else {
            return Err("empty buffer shape".into());
        };
        if row.is_none() && axes.len() == 1 && !axes[0].terms.is_empty() && dims[1] == constant(1) {
            return Ok(vec![position, constant(0)]);
        }
        if let Some(row) = row {
            if axes.len() != 1 || axes[0].terms.is_empty() {
                return Err("unexpected symbolic pitch".into());
            }
            return Ok(vec![position, row]);
        }
        for axis in axes {
            if !axis.terms.is_empty() {
                return Err("unresolved symbolic row stride".into());
            }
            let d = axis.constant;
            if d <= 0 {
                return Err("nonpositive buffer dimension".into());
            }
            let mut next = constant(position.constant.div_euclid(d));
            position.constant = position.constant.rem_euclid(d);
            for term in &mut position.terms {
                let coeff = term.coeff / d;
                if coeff != 0 {
                    next.terms.push(LinearTerm { coeff, ..*term });
                }
                term.coeff %= d;
            }
            position.terms.retain(|t| t.coeff != 0);
            let (carry, col) = self.ctx.div_mod(&position, d)?;
            coords.push(col);
            position = checked(add(&next, &carry))?;
        }
        coords.push(position);
        Ok(coords)
    }

    fn global(&mut self, address: Value, bytes: u32) -> Result<Global, String> {
        let Some(Base::Global(buf_id)) = address.base else {
            return Err("global access without buffer provenance".into());
        };
        let buffer = self.buffer(buf_id)?;
        let size = buffer.elem_bytes;
        if bytes == 0 || !bytes.is_multiple_of(size) {
            return Err(format!("{bytes}-byte access to {size}-byte elements"));
        }
        let position = divide(&address.expr, size.into())
            .ok_or_else(|| format!("offset not divisible by element size {size}"))?;
        // A symbolic pitch cannot be dropped when identifying an element.
        let flat_index = (!buffer.writable && size == 4 && bytes == size && address.row.is_none())
            .then(|| position.duplicate());
        let dims = dup_linear_exprs(&buffer.dims);
        let coords = self.coordinates(position, address.row, &dims)?;
        let addr_width = if address.narrow {
            AddrWidth::U32Offset
        } else {
            AddrWidth::U64Offset
        };
        Ok(Global {
            buf_id,
            coords,
            flat_index,
            width_elems: bytes / size,
            addr_width,
        })
    }

    fn load_store(&mut self, env: &mut Env, inst: &PtxInst) -> Result<Option<CoreInst>, String> {
        let [first, second] = inst.operands.as_slice() else {
            return Err("expected two memory operands".into());
        };
        if inst.modifiers.iter().any(|modifier| {
            ptx_type_bytes(modifier).is_none()
                && !matches!(
                    modifier.as_str(),
                    "global"
                        | "param"
                        | "shared"
                        | "v2"
                        | "v4"
                        | "ca"
                        | "cg"
                        | "cs"
                        | "nc"
                        | "L2::cache_hint"
                        | "L2::256B"
                        | "L1::no_allocate"
                )
        }) {
            return Err(format!("unsupported memory modifier in `{inst}`"));
        }
        let store = inst.opcode == "st";
        let (mem, data) = if store {
            (first, second)
        } else {
            (second, first)
        };
        let lanes = if let Operand::Tuple(regs) = data {
            id(regs.len())?
        } else {
            1
        };
        if lanes != ptx_vec_len(inst) {
            return Err("memory vector width mismatch".into());
        }
        if inst.has_modifier("param") && !store {
            let (Operand::Reg(name), Operand::Mem { base, offset: 0 }) = (data, mem) else {
                return Err("expected scalar parameter load".into());
            };
            let value = self
                .params
                .get(base)
                .ok_or_else(|| format!("unknown parameter `{base}`"))?
                .clone();
            if ptx_elem_bytes(inst) != Some(if value.base.is_some() { 8 } else { 4 }) {
                return Err("parameter load width mismatch".into());
            }
            env.forget(name);
            env.values.insert(name.clone(), value);
            return Ok(None);
        }
        let width = ptx_elem_bytes(inst).ok_or("unknown access width")? * ptx_vec_len(inst);
        let address = self.address(env, mem)?;
        if !store {
            data.for_each_defined_reg(|name| env.forget(name));
        }
        if inst.has_modifier("shared") {
            let Some(Base::Shared(region_id)) = address.base else {
                return Err("shared access without region provenance".into());
            };
            if !store
                && inst.has_modifier("u32")
                && let Operand::Reg(name) = data
            {
                let value = self.ctx.fresh(VarScope::ThreadLocal, 0, u32::MAX.into())?;
                env.values.insert(name.clone(), Value::integer(value));
            }
            let Value {
                expr: byte_offset,
                swizzle,
                swizzle_row,
                ..
            } = address;
            return Ok(Some(if store {
                CoreInst::SharedStore {
                    region_id,
                    byte_offset,
                    width_bytes: width,
                    swizzle,
                    swizzle_row,
                }
            } else {
                CoreInst::SharedLoad {
                    region_id,
                    byte_offset,
                    width_bytes: width,
                    swizzle,
                    swizzle_row,
                }
            }));
        }
        if !inst.has_modifier("global") {
            return Err("generic pointer access".into());
        }
        let Global {
            buf_id,
            coords,
            flat_index,
            width_elems,
            addr_width,
        } = self.global(address, width)?;
        if store {
            let slot_expr = if self.buffer(buf_id)?.null_slot_protected {
                coords.last().map(LinearExpr::duplicate)
            } else {
                None
            };
            return Ok(Some(CoreInst::GlobalStore {
                buf_id,
                coords,
                width_elems,
                addr_width,
                atomic: None,
                slot_expr,
                store_mode: GlobalStoreMode::Unicast,
                is_cross_rank: false,
            }));
        }
        if let Operand::Reg(name) = data
            && inst.has_modifier("u32")
            && width == 4
        {
            let mut bounds = (0, i64::from(u32::MAX));
            let buffer = self.buffer(buf_id)?;
            let uniform = !buffer.writable && coords.iter().all(LinearExpr::is_cta_uniform);
            let mut invariant = ArrayElemInvariant::None;
            if let ParamSpec::Buffer {
                access: BufferAccess::In,
                dtype: SpecDType::U32,
                value_range,
                elem_invariant,
                ..
            } = &self.spec.params[buf_id as usize]
            {
                if let Some(r) = value_range {
                    bounds = (r.min.ceil() as i64, r.max.floor() as i64);
                }
                invariant = match *elem_invariant {
                    Some(BufferElemInvariant::Unique) => ArrayElemInvariant::Unique,
                    Some(BufferElemInvariant::UniqueExcept { value }) => {
                        ArrayElemInvariant::UniqueExcept { sentinel: value }
                    }
                    None => ArrayElemInvariant::None,
                };
            }
            let value = self.ctx.fresh(
                if uniform {
                    VarScope::CtaUniform
                } else {
                    VarScope::ThreadLocal
                },
                bounds.0,
                bounds.1,
            )?;
            let val_var = value.terms[0].var_id;
            self.ctx.loaded_indices.insert(inst.site_id, val_var);
            if let Some(flat_index) = flat_index {
                self.ctx.array_reads.push(ArrayReadDef {
                    val_var,
                    buf_id,
                    flat_index,
                    invariant,
                });
            }
            env.values.insert(name.clone(), Value::integer(value));
        }
        let cache_hint = if inst.has_modifier("L2::cache_hint") {
            CacheHint::L2EvictFirst
        } else if inst.has_modifier("L2::256B") {
            CacheHint::L2Prefetch256B
        } else if inst.has_modifier("L1::no_allocate") {
            CacheHint::NoAllocate
        } else {
            CacheHint::None
        };
        Ok(Some(CoreInst::GlobalLoad {
            buf_id,
            coords,
            width_elems,
            addr_width,
            cache_hint,
            is_multimem_reduce: false,
            is_cross_rank: false,
        }))
    }

    fn copy(&mut self, env: &Env, inst: &PtxInst) -> Result<CoreInst, String> {
        match (inst.full_mnemonic().as_str(), inst.operands.as_slice()) {
            ("cp.async.commit_group", []) => Ok(CoreInst::CpAsyncCommit),
            ("cp.async.wait_group", [Operand::ImmInt(n)]) => Ok(CoreInst::CpAsyncWaitGroup {
                max_pending: u32::try_from(*n).map_err(|e| e.to_string())?,
            }),
            (
                "cp.async.cg.shared.global" | "cp.async.ca.shared.global",
                [dst, src, Operand::ImmInt(n), rest @ ..],
            ) if matches!(n, 4 | 8 | 16)
                && rest.len() <= 1
                && (*n == 16 || inst.has_modifier("ca")) =>
            {
                let dst = self.address(env, dst)?;
                let Some(Base::Shared(dst_region_id)) = dst.base else {
                    return Err("invalid copy destination".into());
                };
                let bytes = *n as u32;
                let src_guard = if let Some(size) = rest.first() {
                    let size = self.value(env, size)?;
                    let (lo, hi) = self.ctx.interval(size.scalar()?)?;
                    if lo < 0 || hi > *n {
                        return Err("invalid copy source size".into());
                    }
                    if let [t] = size.expr.terms.as_slice()
                        && t.coeff == 1
                        && size.expr.constant == 0
                        && let Some(guard) = self.nonzero_guards.get(&t.var_id)
                    {
                        Some(guard.duplicate())
                    } else {
                        Some(cmp(size.expr, CmpOp::Gt, constant(0)))
                    }
                } else {
                    None
                };
                let Global {
                    buf_id,
                    coords,
                    width_elems,
                    addr_width,
                    ..
                } = self.global(self.address(env, src)?, bytes)?;
                Ok(CoreInst::CpAsync {
                    buf_id,
                    src_coords: coords,
                    width_elems,
                    addr_width,
                    src_guard,
                    dst_region_id,
                    dst_byte_offset: dst.expr,
                    dst_width_bytes: bytes,
                    dst_swizzle: dst.swizzle,
                    dst_swizzle_row: dst.swizzle_row,
                })
            }
            _ => Err(format!("unsupported async copy `{inst}`")),
        }
    }

    fn collective(
        &self,
        env: &mut Env,
        inst: &PtxInst,
        active_lanes_mask: u32,
    ) -> Result<CoreInst, String> {
        let operands = inst.operands.as_slice();
        let result = match (inst.opcode.as_str(), operands) {
            ("shfl", [_, _, _, Operand::ImmInt(clamp), Operand::ImmInt(mask)])
                if inst.has_modifier("sync") =>
            {
                CoreInst::ShflSync {
                    membermask: *mask as u32,
                    active_lanes_mask,
                    subwarp_width: 32 - ((*clamp >> 8) & 31) as u32,
                }
            }
            ("mma", [_, _, _, _]) => {
                let desc = MmaDescriptor::parse(inst)?;
                let kind = match desc.kind {
                    ptx::MmaKind::M16N8K16Bf16 => MmaKind::M16N8K16Bf16,
                    ptx::MmaKind::M16N8K16F16 => MmaKind::M16N8K16F16,
                    ptx::MmaKind::M16N8K32Fp8 {
                        a_is_e5m2,
                        b_is_e5m2,
                    } => MmaKind::M16N8K32Fp8 {
                        a_is_e5m2,
                        b_is_e5m2,
                    },
                    _ => return Err("unsupported block-scaled MMA".into()),
                };
                let acc_dtype = match desc.d_dtype {
                    ptx::DType::F32 => DType::F32,
                    ptx::DType::F16 => DType::F16,
                    _ => return Err("unsupported accumulator".into()),
                };
                CoreInst::MmaSync {
                    kind,
                    membermask: u32::MAX,
                    active_lanes_mask,
                    acc_dtype,
                    sfa_row_expr: constant(0),
                    sfb_col_expr: constant(0),
                }
            }
            ("ldmatrix", [_, src])
                if ["sync", "aligned", "m8n8", "shared", "b16"]
                    .iter()
                    .all(|s| inst.has_modifier(s)) =>
            {
                let a = self.address(env, src)?;
                let Some(Base::Shared(region_id)) = a.base else {
                    return Err("matrix load without region provenance".into());
                };
                let (tile_rows, addr_lanes) = if inst.has_modifier("x4") {
                    (16, 32)
                } else if inst.has_modifier("x2") {
                    (16, 16)
                } else {
                    (8, 8)
                };
                let row_bytes = a
                    .expr
                    .terms
                    .iter()
                    .filter(|t| t.scope == VarScope::ThreadLocal)
                    .map(|t| t.coeff.unsigned_abs())
                    .filter(|x| x.is_multiple_of(16))
                    .max()
                    .and_then(|x| u32::try_from(x).ok())
                    .ok_or("unknown matrix row stride")?;
                CoreInst::LdMatrix {
                    region_id,
                    byte_offset: a.expr,
                    width_bytes: 16,
                    membermask: u32::MAX,
                    active_lanes_mask,
                    swizzle: a.swizzle,
                    swizzle_row: a.swizzle_row,
                    tile_rows,
                    row_bytes,
                    addr_lanes,
                }
            }
            _ => return Err(format!("unsupported collective `{inst}`")),
        };
        operands[0].for_each_defined_reg(|name| env.forget(name));
        Ok(result)
    }

    pub(super) fn instruction(
        &mut self,
        env: &mut Env,
        inst: &PtxInst,
        active: u32,
    ) -> Result<Option<CoreInst>, String> {
        match inst.opcode.as_str() {
            "ld" | "st" => self.load_store(env, inst),
            "cp" => self.copy(env, inst).map(Some),
            "shfl" | "ldmatrix" | "mma" => self.collective(env, inst, active).map(Some),
            "bar" if inst.has_modifier("sync") && inst.operands == [Operand::ImmInt(0)] => {
                Ok(Some(CoreInst::BarSync))
            }
            "ret" | "exit" => Ok(Some(CoreInst::Return)),
            "griddepcontrol" if inst.has_modifier("wait") => Ok(Some(CoreInst::GridDepWait)),
            _ => self.dataflow(env, inst),
        }
    }
}
