//! Fixed-width vector transforms and state updates.
use super::*;

#[function(outputs(y))]
fn scale(x: Value<Real, 1>, factor: Value<Real, 1>) -> Value<Real, 1> {
    x * factor.at(x.indices().integer_like(0))
}

pub fn normalize(target: TargetArch) -> Result<Submission> {
    let op = scale::freeze(
        scale::Tensors {
            x: bounded(32, 2048),
            factor: bounded(1, 8),
            y: Tensor::f32([32]),
        },
        contract(1, -8),
    )
    .map_err(|e| format!("{e:?}"))?;
    build(&op, launch("normalize", target, 32), |k, op| {
        let off = rows::offset(k)?;
        let x = load(k, op.ports().x, off)?;
        let (p, f) = (k.rd()?, k.f32()?);
        let p = k.ld_param_u64(p, op.ports().factor)?;
        let f = k.ld_global_f32(f, p)?;
        let result = k.mul_rn_f32(x.reg(), x, f)?;
        store(k, op.ports().y, off, result, true)
    })
    .map_err(|e| format!("{e:?}"))
}

#[function(outputs(y))]
fn mean(x: Value<Real, 1>) -> Value<Real, 1> {
    let i = x.indices_in(32);
    (x.at(i) + x.at(i + i.integer_like(32))) * dy(0.5)
}

pub fn average(target: TargetArch) -> Result<Submission> {
    let op = mean::freeze(
        mean::Tensors {
            x: bounded(64, 4),
            y: Tensor::f32([32]),
        },
        contract(1, -20),
    )
    .map_err(|e| format!("{e:?}"))?;
    build(&op, launch("average", target, 32), |k, op| {
        let off = rows::offset(k)?;
        let a = load(k, op.ports().x, off)?;
        let other = k.add_u64_imm(off.reg(), off, 128)?;
        let b = load(k, op.ports().x, other)?;
        let sum = k.add_rn_f32(a.reg(), a, b)?;
        let result = k.mul_rn_f32(sum.reg(), sum, 0.5f32.to_bits())?;
        let off = rows::offset(k)?;
        store(k, op.ports().y, off, result, true)
    })
    .map_err(|e| format!("{e:?}"))
}

#[function(outputs(next = state))]
fn update(x: Value<Real, 1>, state: Value<Real, 1>) -> Value<Real, 1> {
    let _ = state;
    x
}

pub fn persist(target: TargetArch) -> Result<Submission> {
    let t = Tensor::f32([32]);
    let op = update::freeze(update::Tensors { x: t, state: t }, contract(0, 0))
        .map_err(|e| format!("{e:?}"))?;
    // One thread owns the entire InOut row, including every read and write.
    build(&op, Launch::scalar("persist", target), |k, op| {
        let (x, y, a, b, v) = (k.rd()?, k.rd()?, k.rd()?, k.rd()?, k.f32()?);
        let x = k.ld_param_u64(x, op.ports().x)?;
        let y = k.ld_param_u64(y, op.ports().next)?;
        for i in 0..32 {
            let src = k.add_u64_imm(a, x, i * 4)?;
            let dst = k.add_u64_imm(b, y, i * 4)?;
            let value = k.ld_global_f32(v, src)?;
            k.st_global_f32(dst, value)?;
        }
        Ok(())
    })
    .map_err(|e| format!("{e:?}"))
}

#[function(outputs(keys, values))]
fn split(x: Value<Real, 1>) -> (Value<Real, 1>, Value<Real, 1>) {
    let i = x.indices_in(32);
    (x.at(i), x.at(i + i.integer_like(32)))
}

pub fn unpack(target: TargetArch) -> Result<Submission> {
    let t = Tensor::f32([32]);
    let op = split::freeze(
        split::Tensors {
            x: Tensor::f32([64]),
            keys: t,
            values: t,
        },
        contract(0, 0),
    )
    .map_err(|e| format!("{e:?}"))?;
    build(&op, launch("unpack", target, 32), |k, op| {
        let off = rows::offset(k)?;
        let a = load(k, op.ports().x, off)?;
        let second = k.rd()?;
        let second = k.add_u64_imm(second, off, 128)?;
        let b = load(k, op.ports().x, second)?;
        let keys = ptr(k, op.ports().keys, off)?;
        let values = ptr(k, op.ports().values, off)?;
        k.bar_sync()?;
        k.st_global_f32(keys, a)?;
        k.st_global_f32(values, b)
    })
    .map_err(|e| format!("{e:?}"))
}
