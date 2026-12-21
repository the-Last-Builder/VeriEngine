use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Value as Json, json};
use verikernel::{Launch, SpecialReg, Submission, TargetArch, build};
use verimath::{
    Contract, CoreDy, CoreValueRange, Real, Tensor, TolerancePolicy, ToleranceScale, Value,
    function,
};

const ARCH: TargetArch = TargetArch::Sm120;

#[function(outputs(y))]
fn copy(x: Value<Real, 1>) -> Value<Real, 1> {
    x
}

#[function(outputs(y))]
fn row_sum(x: Value<Real, 1>) -> Value<Real, 1> {
    x.sum()
}

#[function(outputs(y))]
fn first(x: Value<Real, 1>) -> Value<Real, 1> {
    x.at(x.indices_in(1))
}

#[function(outputs(y, next = state))]
fn exchange(x: Value<Real, 1>, state: Value<Real, 1>) -> (Value<Real, 1>, Value<Real, 1>) {
    (state, x)
}

fn budget() -> Contract {
    Contract::algebraic(TolerancePolicy::Bounded {
        abs_tol: CoreDy { m: 1, e: -18 },
        rel_tol: CoreDy { m: 0, e: 0 },
        scale: ToleranceScale::Exact,
    })
}

fn inputs(n: u64) -> Tensor<Real, 1> {
    Tensor::f32([n]).range(CoreValueRange {
        lo: CoreDy { m: -1, e: 0 },
        hi: CoreDy { m: 1, e: 0 },
    })
}

fn copy_kernel(n: u32, grid: bool) -> Submission {
    let op = copy::freeze(
        copy::Tensors {
            x: inputs(n.into()),
            y: Tensor::f32([n.into()]),
        },
        budget(),
    )
    .unwrap();
    let launch = Launch {
        grid: [if grid { n.into() } else { 1 }, 1, 1],
        block: [if grid { 1 } else { n }, 1, 1],
        ..Launch::scalar("copy_columns", ARCH)
    };
    build(&op, launch, |k, op| {
        let (x, y, lane, off, v) = (k.rd()?, k.rd()?, k.r()?, k.rd()?, k.f32()?);
        let x = k.ld_param_u64(x, op.ports().x)?;
        let y = k.ld_param_u64(y, op.ports().y)?;
        let lane = k.read_special(
            lane,
            if grid {
                SpecialReg::CtaIdX
            } else {
                SpecialReg::TidX
            },
        )?;
        let off = k.mul_wide_u32(off, lane, 4)?;
        let x = k.add_u64(x.reg(), x, off)?;
        let y = k.add_u64(y.reg(), y, off)?;
        let v = k.ld_global_f32(v, x)?;
        k.st_global_f32(y, v)
    })
    .unwrap()
}

fn sum_kernel() -> Submission {
    let op = row_sum::freeze(
        row_sum::Tensors {
            x: inputs(2),
            y: Tensor::f32([1]),
        },
        budget(),
    )
    .unwrap();
    build(&op, Launch::scalar("sum_columns", ARCH), |k, op| {
        let (x, y, a, b) = (k.rd()?, k.rd()?, k.f32()?, k.f32()?);
        let x = k.ld_param_u64(x, op.ports().x)?;
        let y = k.ld_param_u64(y, op.ports().y)?;
        let a = k.ld_global_f32(a, x)?;
        let x = k.add_u64_imm(x.reg(), x, 4)?;
        let b = k.ld_global_f32(b, x)?;
        let sum = k.add_rn_f32(a.reg(), a, b)?;
        k.st_global_f32(y, sum)
    })
    .unwrap()
}

fn first_kernel(width: u64) -> Submission {
    let op = first::freeze(
        first::Tensors {
            x: inputs(width),
            y: Tensor::f32([1]),
        },
        budget(),
    )
    .unwrap();
    build(&op, Launch::scalar("first_column", ARCH), |k, op| {
        let (x, y, v) = (k.rd()?, k.rd()?, k.f32()?);
        let x = k.ld_param_u64(x, op.ports().x)?;
        let y = k.ld_param_u64(y, op.ports().y)?;
        let v = k.ld_global_f32(v, x)?;
        k.st_global_f32(y, v)
    })
    .unwrap()
}

fn exchange_kernel() -> Submission {
    let t = Tensor::f32([1]);
    let op = exchange::freeze(
        exchange::Tensors {
            x: t,
            state: t,
            y: t,
        },
        budget(),
    )
    .unwrap();
    build(&op, Launch::scalar("exchange_page", ARCH), |k, op| {
        let (x, state, y, v) = (k.rd()?, k.rd()?, k.rd()?, k.f32()?);
        let x = k.ld_param_u64(x, op.ports().x)?;
        let state = k.ld_param_u64(state, op.ports().state)?;
        let y = k.ld_param_u64(y, op.ports().y)?;
        let previous = k.ld_global_f32(v, state)?;
        k.st_global_f32(y, previous)?;
        let next = k.ld_global_f32(v, x)?;
        k.st_global_f32(state, next)
    })
    .unwrap()
}

pub fn guard(label: &str, min: u64, max: u64) -> Json {
    json!({"min":min,"max":max,"spec":format!("{label}.s"),"program":format!("{label}.p"),
        "launch":format!("{label}.l")})
}

fn write(dir: &Path, label: &str, kernel: Submission) {
    let (s, p, l) = kernel.frames();
    match verikernel_check::verify(s, p, l, None).verdict {
        verikernel_check::Verdict::Pass(_) => (),
        verikernel_check::Verdict::Invalid(e) => panic!("{label} invalid {e:?}"),
        verikernel_check::Verdict::Fail(e) => panic!("{label} failed {e:?}"),
        verikernel_check::Verdict::Inconclusive(e) => panic!("{label} inconclusive {e:?}"),
    }
    for (ext, bytes) in [("s", s), ("p", p), ("l", l)] {
        fs::write(dir.join(format!("{label}.{ext}")), bytes).unwrap();
    }
}

pub fn prepare(dir: &Path) -> Json {
    for n in [1, 2, 4] {
        write(dir, &format!("copy{n}"), copy_kernel(n, false));
        write(dir, &format!("grid{n}"), copy_kernel(n, true));
    }
    write(dir, "reduce", sum_kernel());
    write(dir, "first", first_kernel(2));
    write(dir, "wide", first_kernel(1025));
    write(dir, "state", exchange_kernel());
    let rows = json!([{"Rows":{"dim":0,"width":1}}]);
    json!({
        "program":"evaluate","target_sm":"sm_120","domains":[{"name":"rows","max":2}],
        "slots":[
            {"name":"source","role":"Input","dtype":"F32","shape":[{"Fixed":4}]},
            {"name":"columns","role":"Scratch","dtype":"F32","shape":[{"Fixed":4}]},
            {"name":"total","role":"Scratch","dtype":"F32","shape":[{"Fixed":1}]},
            {"name":"pages","role":{"Paged":{"capacity":8}},"dtype":"F32","shape":[{"Fixed":1}]},
            {"name":"prior","role":"Output","dtype":"F32","shape":[{"Fixed":1}]},
            {"name":"values","role":"Input","dtype":"F32","shape":rows},
            {"name":"copied","role":"Output","dtype":"F32","shape":rows}
        ],
        "stages":[
            {"name":"specialize","axis":0,"bindings":[{"slot":5,"access":"In"},{"slot":6,"access":"Out"}],
                "buckets":[guard("copy1",1,1),guard("copy2",2,2)]},
            {"name":"project","axis":0,"bindings":[{"slot":0,"access":"In"},{"slot":1,"access":"Out"}],
                "buckets":[guard("copy4",1,2)]},
            {"name":"reduce","axis":0,"bindings":[{"slot":1,"access":"In"},{"slot":2,"access":"Out"}],
                "reduction":{"world_size":2,"width":2,"ends":[2,4],"local_error":1,
                    "add_error":1,"total_error":3,"exponent":-18},"buckets":[guard("reduce",1,2)]},
            {"name":"persist","axis":0,"bindings":[{"slot":2,"access":"In"},
                {"slot":3,"page":2,"access":"InOut"},{"slot":4,"access":"Out"}],
                "buckets":[guard("state",1,2)]}
        ],
        "writes":[{"slot":3,"index":2}]
    })
}

pub struct Case {
    pub dir: PathBuf,
    pub input: Json,
}

impl Case {
    pub fn new() -> Self {
        static ID: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "step-cert-{}-{}",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        let input = prepare(&dir);
        Self { dir, input }
    }
    pub fn save(&self) -> PathBuf {
        let p = self.dir.join("step.json");
        fs::write(&p, serde_json::to_vec_pretty(&self.input).unwrap()).unwrap();
        p
    }
}

impl Drop for Case {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.dir).unwrap();
    }
}
