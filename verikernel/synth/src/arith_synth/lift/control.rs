use super::*;
use std::collections::BTreeSet;
use std::ops::Range;
use verikernel_certified::general::vc_gen::MAX_CONTROL_NESTING_DEPTH;

fn condition(cond: &BranchCond, invert: bool) -> BranchCond {
    let (yes, no) = if invert {
        (&cond.when_false, &cond.when_true)
    } else {
        (&cond.when_true, &cond.when_false)
    };
    BranchCond {
        when_true: duplicate_guards(yes),
        when_false: duplicate_guards(no),
        residual_scope: cond.residual_scope,
        exact_partition: cond.exact_partition,
    }
}

impl Env {
    fn fork(&self) -> Self {
        Self {
            values: self.values.clone(),
            predicates: self
                .predicates
                .iter()
                .map(|(name, cond)| (name.clone(), condition(cond, false)))
                .collect(),
        }
    }
    fn join(&mut self, other: &Self) {
        self.values
            .retain(|name, x| other.values.get(name) == Some(x));
        self.predicates
            .retain(|name, x| other.predicates.get(name) == Some(x));
    }
}

struct Flow<'a> {
    instructions: Vec<&'a PtxInst>,
    targets: BTreeMap<usize, usize>,
    back_edges: BTreeMap<usize, usize>,
}

impl<'a> Flow<'a> {
    fn new(entry: &'a PtxEntry) -> Result<Self, String> {
        let mut instructions = vec![];
        let mut labels = BTreeMap::new();
        for stmt in &entry.stmts {
            match stmt {
                PtxStmt::Inst(i) => instructions.push(i),
                PtxStmt::Label { name, .. } => {
                    labels.insert(name, instructions.len());
                }
                PtxStmt::Pragma { .. } => {}
                PtxStmt::Scope(_) => return Err("unexpected scope after normalization".into()),
            }
        }
        let mut targets = BTreeMap::new();
        let mut back_edges = BTreeMap::new();
        for (pc, i) in instructions.iter().enumerate() {
            if i.opcode == "bra" {
                let [Operand::Ident(name)] = i.operands.as_slice() else {
                    return Err(format!("unsupported branch `{i}`"));
                };
                let target = *labels
                    .get(name)
                    .ok_or_else(|| format!("unknown label `{name}`"))?;
                targets.insert(pc, target);
                if target <= pc && back_edges.insert(target, pc).is_some() {
                    return Err("multiple loop latches".into());
                }
            }
        }
        Ok(Self {
            instructions,
            targets,
            back_edges,
        })
    }
}

impl Lifter<'_> {
    pub(super) fn lower(&mut self, entry: &PtxEntry) -> Result<Vec<CoreStmt>, String> {
        let flow = Flow::new(entry)?;
        self.block(
            &flow,
            &mut Env::default(),
            0..flow.instructions.len(),
            u32::MAX,
            MAX_CONTROL_NESTING_DEPTH,
        )
    }

    fn block(
        &mut self,
        flow: &Flow,
        env: &mut Env,
        span: Range<usize>,
        active: u32,
        depth: usize,
    ) -> Result<Vec<CoreStmt>, String> {
        let mut body = vec![];
        let mut pc = span.start;
        while pc < span.end {
            let inst = flow.instructions[pc];
            let site_id = inst.site_id;
            if let Some(&latch) = flow.back_edges.get(&pc) {
                if depth == 0 || latch >= span.end {
                    return Err(format!("ptx:{}: unsupported loop nesting", inst.line));
                }
                body.push(
                    self.while_loop(flow, env, pc..latch, active, depth - 1)
                        .map_err(|e| format!("ptx:{}: {e}", inst.line))?,
                );
                pc = latch + 1;
                continue;
            }
            if let Some(guard) = &inst.guard {
                if depth == 0 {
                    return Err("control depth exceeded".into());
                }
                let pred = env.predicates.get(&guard.pred_reg).ok_or_else(|| {
                    format!("ptx:{}: unresolved predicate {}", inst.line, guard.pred_reg)
                })?;
                // A forward branch skips the fallthrough arm; predicated instructions
                // execute on the opposite sense of that same guard.
                let branch = inst.opcode == "bra";
                let cond = condition(pred, guard.negated ^ branch);
                let lanes = if cond.is_warp_uniform() { active } else { 0 };
                let mut taken = env.fork();
                let mut else_body = vec![];
                let then_body = if branch {
                    let target = flow.targets[&pc];
                    if target <= pc || target > span.end {
                        return Err(format!("ptx:{}: unstructured branch", inst.line));
                    }
                    let mut end = target;
                    let mut join = target;
                    if let Some(&jump) = flow.targets.get(&(target - 1))
                        && flow.instructions[target - 1].guard.is_none()
                        && jump > target
                    {
                        if jump > span.end {
                            return Err("branch crosses enclosing block".into());
                        }
                        end -= 1;
                        join = jump;
                        else_body = self.block(flow, env, target..join, lanes, depth - 1)?;
                    }
                    let then_body = self.block(flow, &mut taken, pc + 1..end, lanes, depth - 1)?;
                    pc = join;
                    then_body
                } else {
                    pc += 1;
                    self.instruction(&mut taken, inst, lanes)?
                        .into_iter()
                        .map(|inst| CoreStmt::Inst { site_id, inst })
                        .collect()
                };
                env.join(&taken);
                body.push(CoreStmt::If {
                    site_id,
                    cond,
                    then_body,
                    else_body,
                });
            } else {
                if let Some(inst) = self
                    .instruction(env, inst, active)
                    .map_err(|e| format!("ptx:{}: {e}", inst.line))?
                {
                    body.push(CoreStmt::Inst { site_id, inst });
                }
                pc += 1;
            }
        }
        Ok(body)
    }

    fn while_loop(
        &mut self,
        flow: &Flow,
        env: &mut Env,
        span: Range<usize>,
        active: u32,
        depth: usize,
    ) -> Result<CoreStmt, String> {
        let [test, branch, rest @ .., increment] = &flow.instructions[span.clone()] else {
            return Err("expected pre-tested loop".into());
        };
        let [Operand::Reg(pred), Operand::Reg(iv), limit] = test.operands.as_slice() else {
            return Err("expected induction comparison".into());
        };
        let [Operand::Reg(dst), Operand::Reg(src), Operand::ImmInt(step)] =
            increment.operands.as_slice()
        else {
            return Err("expected constant induction step".into());
        };
        let guard = branch
            .guard
            .as_ref()
            .ok_or("expected conditional loop exit")?;
        if test.opcode != "setp"
            || !test.has_modifier("u32")
            || test.guard.is_some()
            || guard.pred_reg != *pred
            || flow.targets.get(&(span.start + 1)) != Some(&(span.end + 1))
            || flow.instructions[span.end].guard.is_some()
            || increment.full_mnemonic() != "add.u32"
            || increment.guard.is_some()
            || dst != iv
            || src != iv
            || *step <= 0
        {
            return Err("unsupported loop induction".into());
        }
        let mut modified = BTreeSet::new();
        for i in rest {
            if let Some(operand) = i.operands.first()
                && !matches!(i.opcode.as_str(), "st" | "bra" | "cp" | "bar")
            {
                operand.for_each_defined_reg(|r| {
                    modified.insert(r);
                });
            }
        }
        if modified.contains(iv.as_str())
            || matches!(limit,Operand::Reg(r) if modified.contains(r.as_str()) || r==iv)
        {
            return Err("loop counter or bound is not invariant".into());
        }
        let init = env
            .values
            .get(iv)
            .ok_or("unknown induction initial value")?
            .scalar()?
            .duplicate();
        let bound = self.value(env, limit)?.scalar()?.duplicate();
        let iv_scope = if init.is_cta_uniform() && bound.is_cta_uniform() {
            VarScope::CtaUniform
        } else {
            VarScope::ThreadLocal
        };
        let op = test.parse_setp_cmp().ok_or("unsupported loop comparison")?;
        let op = if guard.negated { op } else { negate(op) };
        let mut inner = env.fork();
        // Do not carry stale first-iteration definitions into the general iteration.
        for r in modified {
            env.forget(r);
            inner.forget(r);
        }
        env.forget(iv);
        env.forget(pred);
        let iv_expr = self.ctx.fresh(iv_scope, 0, u32::MAX.into())?;
        let iv_var_id = iv_expr.terms[0].var_id;
        let mut cond = BranchCond::linear(cmp(iv_expr.duplicate(), op, bound.duplicate()));
        cond.when_true
            .push(cmp(init.duplicate(), CmpOp::Le, iv_expr.duplicate()));
        cond.exact_partition = false;
        // The body of a canonical induction loop sees init + k*step. Keep the
        // original IV in the structural loop check and its no-wrap obligation.
        let value = if *step > 1 {
            // Round outward so replacing the IV cannot silently narrow a
            // downstream integer no-wrap check during interval propagation.
            let count = u64::from(u32::MAX).div_ceil(*step as u64);
            let iteration = self.ctx.fresh(iv_scope, 0, number(count)?)?;
            let value = checked(add(&init, &checked(scale(&iteration, *step))?))?;
            self.ctx.linear_defs.push((iv_var_id, value.duplicate()));
            value
        } else {
            iv_expr
        };
        inner.values.insert(iv.clone(), Value::integer(value));
        inner
            .predicates
            .insert(pred.clone(), condition(&cond, !guard.negated));
        let lanes = if cond.is_warp_uniform() { active } else { 0 };
        let body = self.block(flow, &mut inner, span.start + 2..span.end - 1, lanes, depth)?;
        let bound = LoopBound {
            iv_var_id,
            iv_scope,
            iv_coeff: 1,
            op,
            bound,
            init,
            step: *step,
            min_repr: 0,
            max_repr: u32::MAX.into(),
            body_guard: None,
            toggle_var_id: None,
            stage_var_shifts: vec![],
        };
        Ok(CoreStmt::Loop {
            site_id: branch.site_id,
            loop_kind: GeneralLoopKind::While,
            cond,
            bound: Some(bound),
            body,
        })
    }
}
