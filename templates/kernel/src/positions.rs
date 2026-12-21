//! Construct one period of the position table during initialization.
use super::*;
use verikernel::{Launch, Submission, build};
use verimath::{Value, function};

#[function(outputs(y))]
fn positions(x: Value<Real, 1>) -> Value<Real, 1> {
    let i = x.indices_in(17 * 32);
    let row = i.floor_div(i.integer_like(32)) + i.integer_like(1);
    let col = i.floor_mod(i.integer_like(32)) + i.integer_like(1);
    x.at((row * col).floor_mod(i.integer_like(17)))
}

pub fn table(target: TargetArch) -> Result<Submission> {
    let op = positions::freeze(
        positions::Tensors {
            x: Tensor::f32([17]),
            y: Tensor::f32([17 * 32]),
        },
        contract(0, 0),
    )
    .map_err(|e| format!("{e:?}"))?;
    build(&op, Launch::scalar("positions", target), |k, op| {
        let (x, y, src, dst, v) = (k.rd()?, k.rd()?, k.rd()?, k.rd()?, k.f32()?);
        let x = k.ld_param_u64(x, op.ports().x)?;
        let y = k.ld_param_u64(y, op.ports().y)?;
        for i in 0..17 * 32 {
            let index = ((i / 32 + 1) * (i % 32 + 1)) % 17;
            let src = k.add_u64_imm(src, x, index * 4)?;
            let dst = k.add_u64_imm(dst, y, i * 4)?;
            let value = k.ld_global_f32(v, src)?;
            k.st_global_f32(dst, value)?;
        }
        Ok(())
    })
    .map_err(|e| format!("{e:?}"))
}
