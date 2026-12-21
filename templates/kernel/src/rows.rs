//! Independent row copies initialize two consecutive halves. The sum
//! consumes the resulting vector after both producers have completed.
use super::*;
use serde_json::{Value as Json, json};
use std::fs;
use verikernel::{Def, Kernel, Launch, Reg64, SpecialReg, Submission, build};
use verikernel_cli::step_graph::package_step;
use verimath::{Value, function};

const WIDTH: u32 = 32;
const ROWS: u64 = 64;

#[function(outputs(y))]
fn copy(x: Value<Real, 1>) -> Value<Real, 1> {
    x
}

#[function(outputs(y))]
fn add_halves(x: Value<Real, 1>) -> Value<Real, 1> {
    let half = x.const_axis(0).unwrap_or(0) / 2;
    let i = x.indices_in(half);
    x.at(i) + x.at(i + i.integer_like(half as i64))
}

pub(super) fn offset<'k>(k: &mut Kernel<'k>) -> verikernel::Result<Def<'k, Reg64>> {
    let (row, col, off) = (k.r()?, k.r()?, k.rd()?);
    let row = k.read_special(row, SpecialReg::CtaIdX)?;
    let col = k.read_special(col, SpecialReg::TidX)?;
    let i = k.mad_lo_u32(col.reg(), row, WIDTH, col)?;
    k.mul_wide_u32(off, i, 4)
}

pub fn copy_rows(target: TargetArch, rows: u64) -> Result<Submission> {
    let t = Tensor::f32([rows * u64::from(WIDTH)]);
    let op =
        copy::freeze(copy::Tensors { x: t, y: t }, contract(0, 0)).map_err(|e| format!("{e:?}"))?;
    let launch = Launch {
        entry: "copy_rows",
        target,
        grid: [rows, 1, 1],
        block: [WIDTH, 1, 1],
    };
    build(&op, launch, |k, op| {
        let (x, y, val) = (k.rd()?, k.rd()?, k.f32()?);
        let x = k.ld_param_u64(x, op.ports().x)?;
        let y = k.ld_param_u64(y, op.ports().y)?;
        let off = offset(k)?;
        let x = k.add_u64(x.reg(), x, off)?;
        let y = k.add_u64(y.reg(), y, off)?;
        let val = k.ld_global_f32(val, x)?;
        // The block is one full warp. Use the joint execution rule at all grid sizes.
        k.bar_sync()?;
        k.st_global_f32(y, val)
    })
    .map_err(|e| format!("copy rows: {e:?}"))
}

pub fn copy_one(target: TargetArch) -> Result<Submission> {
    let t = Tensor::f32([1]);
    let op =
        copy::freeze(copy::Tensors { x: t, y: t }, contract(0, 0)).map_err(|e| format!("{e:?}"))?;
    build(&op, Launch::scalar("copy_one", target), |k, op| {
        let (x, y, v) = (k.rd()?, k.rd()?, k.f32()?);
        let x = k.ld_param_u64(x, op.ports().x)?;
        let y = k.ld_param_u64(y, op.ports().y)?;
        let v = k.ld_global_f32(v, x)?;
        k.st_global_f32(y, v)
    })
    .map_err(|e| format!("{e:?}"))
}

pub fn sum_rows(target: TargetArch, rows: u64, reverse: bool) -> Result<Submission> {
    let n = rows * u64::from(WIDTH);
    let op = add_halves::freeze(
        add_halves::Tensors {
            x: bounded(2 * n, 4),
            y: Tensor::f32([n]),
        },
        contract(1, -20),
    )
    .map_err(|e| format!("{e:?}"))?;
    let entry = if reverse {
        "add_halves_reverse"
    } else {
        "add_halves"
    };
    let launch = Launch {
        entry,
        target,
        grid: [rows, 1, 1],
        block: [WIDTH, 1, 1],
    };
    build(&op, launch, |k, op| {
        let (x, y, blocks, span, a, b) = (k.rd()?, k.rd()?, k.r()?, k.rd()?, k.f32()?, k.f32()?);
        let x = k.ld_param_u64(x, op.ports().x)?;
        let y = k.ld_param_u64(y, op.ports().y)?;
        let off = offset(k)?;
        let x = k.add_u64(x.reg(), x, off)?;
        let y = k.add_u64(y.reg(), y, off)?;
        let a = k.ld_global_f32(a, x)?;
        let blocks = k.read_special(blocks, SpecialReg::NCtaIdX)?;
        let span = k.mul_wide_u32(span, blocks, WIDTH * 4)?;
        let z = k.add_u64(x.reg(), x, span)?;
        let b = k.ld_global_f32(b, z)?;
        let answer = if reverse {
            k.add_rn_f32(a.reg(), b, a)?
        } else {
            k.add_rn_f32(a.reg(), a, b)?
        };
        k.bar_sync()?;
        k.st_global_f32(y, answer)
    })
    .map_err(|e| format!("sum rows: {e:?}"))
}

fn save(dir: &Path, stem: &str, n: u64, kernel: Submission) -> Result<Json> {
    let label = format!("frames/{stem}-{n}");
    let (s, p, l) = kernel.frames();
    for (ext, data) in [("s", s), ("p", p), ("l", l)] {
        fs::write(dir.join(format!("{label}.{ext}")), data).map_err(|e| e.to_string())?;
    }
    Ok(
        json!({"min":n,"max":n,"spec":format!("{label}.s"),"program":format!("{label}.p"),
        "launch":format!("{label}.l")}),
    )
}

fn slot(name: &str, role: Json, width: u32) -> Json {
    json!({"name":name,"role":role,"dtype":"F32","shape":[{"Rows":{"dim":0,"width":width}}]})
}

fn stage(name: &str, src: usize, dst: usize, buckets: &[Json]) -> Json {
    json!({"name":name,"axis":0,"grid_from_axis":true,"bindings":[{"slot":src,"access":"In"},{"slot":dst,"access":"Out"}],
        "buckets":buckets})
}

pub fn package(target: TargetArch, dir: &Path, starter: bool) -> Result<()> {
    fs::create_dir_all(dir.join("frames")).map_err(|e| e.to_string())?;
    let mut sum = Vec::new();
    for n in 1..=ROWS {
        sum.push(save(dir, "sum", n, sum_rows(target, n, !starter)?)?);
    }
    let output = slot("out", json!("Output"), WIDTH);
    let (task, program, slots, stages) = if starter {
        let mut copy = Vec::new();
        for n in 1..=ROWS {
            copy.push(save(dir, "copy", n, copy_rows(target, n)?)?);
        }
        let slots = vec![
            slot("a", json!("Input"), WIDTH),
            slot("left", json!("Scratch"), WIDTH),
            slot("right", json!("Scratch"), WIDTH),
            slot("pair", json!({"Concat":{"left":1,"right":2}}), WIDTH * 2),
            output,
        ];
        let stages = vec![
            stage("branch_left", 0, 1, &copy),
            stage("branch_right", 0, 2, &copy),
            stage("merge_add", 3, 4, &sum),
        ];
        ("step", "forward", slots, stages)
    } else {
        let slots = vec![slot("pair", json!("Input"), WIDTH * 2), output];
        (
            "residual",
            "forward",
            slots,
            vec![stage("residual_add", 0, 1, &sum)],
        )
    };
    let arch = target_arch_str(target);
    let spec = json!({"program":program,"target_sm":arch,"graph_capture":true,
        "repro_cmd":format!("python3 templates/kernel/build.py --arch {arch} --template {task}"),
        "domains":[{"name":"tokens","max":ROWS}],"slots":slots,"writes":[],"stages":stages});
    let path = dir.join("step.json");
    fs::write(&path, serde_json::to_vec(&spec).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    package_step(&path, &dir.join("bundle"), "ptxas").map_err(|e| e.to_string())?;
    Ok(())
}
