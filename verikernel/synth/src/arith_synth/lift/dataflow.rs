use super::*;

impl Value {
    fn plus(mut self, other: Self) -> Result<Self, String> {
        if self.base.is_none() && other.base.is_some() {
            return other.plus(self);
        }
        if other.base.is_some() || self.swizzle != SwizzleKind::Linear || other.row.is_some() {
            return Err("unsupported pointer addition".into());
        }
        self.expr = checked(add(&self.expr, &other.expr))?;
        self.narrow |= other.narrow;
        Ok(self)
    }
}

impl Lifter<'_> {
    fn product(&self, lhs: &Value, rhs: &Value, mut acc: Value) -> Result<Value, String> {
        let (a, b) = (lhs.scalar()?, rhs.scalar()?);
        if b.terms.is_empty() {
            return acc.plus(Value::integer(checked(scale(a, b.constant))?));
        }
        if a.terms.is_empty() {
            return acc.plus(Value::integer(checked(scale(b, a.constant))?));
        }
        // A symbolic row pitch is affine in neither operand jointly. Preserve the
        // row coordinate only if the exact byte pitch matches the bound buffer.
        if let Some(Base::Global(id)) = acc.base
            && acc.row.is_none()
        {
            let buffer = self.buffer(id)?;
            if let [dim, _] = buffer.dims.as_slice() {
                let pitch = checked(scale(dim, buffer.elem_bytes.into()))?;
                if b == &pitch || a == &pitch {
                    acc.row = Some(if b == &pitch { a } else { b }.duplicate());
                    return Ok(acc);
                }
            }
        }
        Err("non-affine product without matching global stride".into())
    }

    fn bit_and(&mut self, x: &LinearExpr, mask: i64) -> Result<LinearExpr, String> {
        let mask = u32::try_from(mask).map_err(|e| e.to_string())?;
        if mask == 0 {
            return Ok(constant(0));
        }
        let shift = mask.trailing_zeros();
        let low = i64::from(mask >> shift) + 1;
        if low.count_ones() != 1 {
            return Err(format!("noncontiguous mask {mask}"));
        }
        let hi = self.ctx.div_mod(x, 1 << shift)?.0;
        let rem = self.ctx.div_mod(&hi, low)?.1;
        checked(scale(&rem, 1 << shift))
    }

    fn xor(&mut self, mut a: Value, b: Value) -> Result<Value, String> {
        let x = b.scalar()?;
        if let Some(Base::Shared(region)) = a.base {
            let [term] = x.terms.as_slice() else {
                return Err("expected shifted row mask".into());
            };
            let mask = self
                .ctx
                .arithmetic
                .definitions
                .iter()
                .find(|d| d.r_var == term.var_id)
                .ok_or("unrecognized XOR mask")?;
            let align = self.contract.shared_regions[region as usize].align_bytes;
            if a.swizzle != SwizzleKind::Linear
                || term.coeff != 16
                || x.constant != 0
                || mask.divisor > u64::from(align) / 16
                || divide(&a.expr, 16).is_none()
            {
                return Err("unsupported XOR geometry".into());
            }
            a.swizzle = match mask.divisor {
                2 => SwizzleKind::Xor32B,
                4 => SwizzleKind::Xor64B,
                8 => SwizzleKind::Xor128B,
                _ => return Err("unsupported XOR period".into()),
            };
            a.swizzle_row = Some(mask.dividend.duplicate());
            return Ok(a);
        }
        // XOR with one constant bit is x +/- 2^k according to that bit of x.
        let m = b.literal()?;
        if m <= 0 || m.count_ones() != 1 {
            return Err("unsupported bitwise XOR".into());
        }
        let bit = self.bit_and(a.scalar()?, m)?;
        a.expr = checked(sub(
            &checked(add(&a.expr, &constant(m)))?,
            &checked(scale(&bit, 2))?,
        ))?;
        Ok(a)
    }

    fn select(&mut self, a: &LinearExpr, b: &LinearExpr, min: bool) -> Result<LinearExpr, String> {
        let ((al, ah), (bl, bh)) = (self.ctx.interval(a)?, self.ctx.interval(b)?);
        let hi = if min { ah.min(bh) } else { ah.max(bh) };
        let x = self.ctx.fresh(VarScope::ThreadLocal, al.min(bl), hi)?;
        if min {
            for operand in [a, b] {
                self.ctx
                    .premises
                    .push(cmp(x.duplicate(), CmpOp::Le, operand.duplicate()));
            }
        }
        self.ctx.arithmetic.disjunctions.push(vec![
            cmp(x.duplicate(), CmpOp::Eq, a.duplicate()),
            cmp(x.duplicate(), CmpOp::Eq, b.duplicate()),
        ]);
        Ok(x)
    }

    fn arithmetic(&mut self, env: &Env, inst: &PtxInst, args: &[Operand]) -> Result<Value, String> {
        let op = inst.opcode.as_str();
        let mnemonic = inst.full_mnemonic();
        if !matches!(
            mnemonic.as_str(),
            "mov.u32"
                | "mov.b32"
                | "mov.u64"
                | "mov.b64"
                | "cvt.u64.u32"
                | "add.u32"
                | "add.u64"
                | "sub.u32"
                | "sub.s32"
                | "mad.lo.u32"
                | "mad.wide.u32"
                | "mul.lo.u32"
                | "mul.wide.u32"
                | "shr.u32"
                | "shl.b32"
                | "div.u32"
                | "rem.u32"
                | "and.b32"
                | "xor.b32"
                | "min.u32"
                | "selp.u32"
        ) {
            return Err(format!("unsupported integer instruction `{inst}`"));
        }
        let get = |i| self.value(env, args.get(i).ok_or("missing arithmetic operand")?);
        let a = get(0)?;
        if op == "mov" {
            return Ok(a);
        }
        if mnemonic == "cvt.u64.u32" {
            a.scalar()?;
            return Ok(Value { narrow: true, ..a });
        }
        let b = get(1)?;
        match op {
            "add" => a.plus(b),
            "sub" if inst.has_modifier("s32") => {
                // Registers are carried as raw unsigned words. Two's-complement
                // subtraction has the same low bits for signed and unsigned inputs.
                let delta = checked(sub(a.scalar()?, b.scalar()?))?;
                Ok(Value::integer(self.ctx.div_mod(&delta, 1 << 32)?.1))
            }
            "sub" => Ok(Value::integer(checked(sub(a.scalar()?, b.scalar()?))?)),
            "mad" | "mul" => {
                if !inst.has_modifier("lo") && !inst.has_modifier("wide") {
                    return Err("expected low or wide multiply".into());
                }
                let acc = if op == "mad" {
                    get(2)?
                } else {
                    Value::integer(constant(0))
                };
                self.product(&a, &b, acc)
            }
            "shr" | "shl" => {
                let shift = u32::try_from(b.literal()?).map_err(|e| e.to_string())?;
                if shift >= 32 {
                    return Err("unsupported shift count".into());
                }
                let x = if op == "shr" {
                    self.ctx.div_mod(a.scalar()?, 1 << shift)?.0
                } else {
                    let bits = checked(scale(a.scalar()?, 1 << shift))?;
                    self.ctx.div_mod(&bits, 1 << 32)?.1
                };
                Ok(Value::integer(x))
            }
            "div" | "rem" => {
                let (q, r) = self.ctx.div_mod(a.scalar()?, b.literal()?)?;
                Ok(Value::integer(if op == "div" { q } else { r }))
            }
            "and" => Ok(Value::integer(self.bit_and(a.scalar()?, b.literal()?)?)),
            "xor" => self.xor(a, b),
            "min" | "selp" => {
                let x = self.select(a.scalar()?, b.scalar()?, op == "min")?;
                if op == "selp"
                    && let [_, _, Operand::Reg(pred)] = args
                    && let Some(cond) = env.predicates.get(pred)
                    && cond.exact_partition
                    && let (Ok(yes), Ok(no)) = (a.literal(), b.literal())
                    && yes >= 0
                    && no >= 0
                    && (yes == 0) != (no == 0)
                    && let [row] = (if yes > 0 {
                        &cond.when_true
                    } else {
                        &cond.when_false
                    })
                    .as_slice()
                {
                    self.nonzero_guards
                        .insert(x.terms[0].var_id, row.duplicate());
                }
                Ok(Value::integer(x))
            }
            _ => Err(format!("unsupported integer opcode `{inst}`")),
        }
    }

    fn predicate(&self, env: &Env, inst: &PtxInst, args: &[Operand]) -> Result<BranchCond, String> {
        if inst.opcode == "setp" && inst.has_modifier("u32") {
            let [a, b] = args else {
                return Err("unsupported setp operands".into());
            };
            let op = inst.parse_setp_cmp().ok_or("unsupported setp comparison")?;
            return Ok(BranchCond::linear(cmp(
                self.value(env, a)?.scalar()?.duplicate(),
                op,
                self.value(env, b)?.scalar()?.duplicate(),
            )));
        }
        if let [Operand::Reg(a), Operand::Reg(b)] = args
            && let (Some(x), Some(y)) = (env.predicates.get(a), env.predicates.get(b))
        {
            let mut result = BranchCond::opaque_non_uniform();
            if x.is_cta_uniform() && y.is_cta_uniform() {
                result.residual_scope = VarScope::CtaUniform;
            }
            if inst.opcode == "and" {
                result.when_true = x
                    .when_true
                    .iter()
                    .chain(&y.when_true)
                    .map(LinearCmp::duplicate)
                    .collect();
            }
            if inst.opcode == "or" {
                result.when_false = x
                    .when_false
                    .iter()
                    .chain(&y.when_false)
                    .map(LinearCmp::duplicate)
                    .collect();
            }
            return Ok(result);
        }
        Ok(BranchCond::opaque_non_uniform())
    }

    pub(super) fn dataflow(
        &mut self,
        env: &mut Env,
        inst: &PtxInst,
    ) -> Result<Option<CoreInst>, String> {
        let Some((dst, args)) = inst.operands.split_first() else {
            return Err(format!("unsupported instruction `{inst}`"));
        };
        if inst.opcode == "setp"
            || (matches!(inst.opcode.as_str(), "and" | "or" | "xor" | "not")
                && inst.has_modifier("pred"))
        {
            let Operand::Reg(name) = dst else {
                return Err("expected predicate register".into());
            };
            let pred = self.predicate(env, inst, args)?;
            env.forget(name);
            env.predicates.insert(name.clone(), pred);
            return Ok(None);
        }
        let op = inst.opcode.as_str();
        let pure = matches!(
            op,
            "mov"
                | "add"
                | "sub"
                | "mul"
                | "mad"
                | "min"
                | "max"
                | "neg"
                | "abs"
                | "shl"
                | "shr"
                | "div"
                | "rem"
                | "and"
                | "xor"
                | "or"
                | "cvt"
                | "selp"
                | "sqrt"
                | "rsqrt"
                | "sin"
                | "cos"
                | "lg2"
                | "ex2"
                | "rcp"
                | "fma"
        );
        if !pure {
            return Err(format!("unsupported instruction `{inst}`"));
        }
        // Floating-point and packed data cannot retain a previous address definition.
        if inst.has_modifier("f32")
            || inst.has_modifier("f16x2")
            || inst.has_modifier("b16")
            || matches!(dst, Operand::Tuple(_))
            || matches!(args, [Operand::Tuple(_)])
        {
            dst.for_each_defined_reg(|name| env.forget(name));
            return Ok(None);
        }
        let Operand::Reg(name) = dst else {
            return Err("expected scalar destination".into());
        };
        let v = match self.arithmetic(env, inst, args) {
            Ok(v) => v,
            // Packed bits, shuffled data and merged loop values can be arbitrary u32s.
            Err(_)
                if matches!(
                    inst.full_mnemonic().as_str(),
                    "mov.b32" | "selp.u32" | "min.u32"
                ) =>
            {
                Value::integer(self.ctx.fresh(VarScope::ThreadLocal, 0, u32::MAX.into())?)
            }
            Err(e) => return Err(e),
        };
        let mut check = None;
        if !inst.has_modifier("wide")
            && matches!(op, "add" | "sub" | "mul" | "mad")
            && inst.has_modifier("u32")
        {
            let (lo, hi) = self.ctx.interval(&v.expr)?;
            if lo < 0 || hi > u32::MAX.into() {
                check = Some(CoreInst::Int32Check {
                    check_expr: v.expr.duplicate(),
                    signed: false,
                });
            }
        }
        env.forget(name);
        env.values.insert(name.clone(), v);
        Ok(check)
    }
}
