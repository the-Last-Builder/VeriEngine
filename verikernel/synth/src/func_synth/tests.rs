use super::*;
use serde_json::json;
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use verikernel_certified::func_dag::check_batch_func_cert;

fn family(spec: &OpSpec) -> &'static str {
    spec.math
        .iter()
        .filter_map(|node| match node {
            MathOp::TopK { .. } => Some((0, "top_k")),
            MathOp::Attention { .. } => Some((1, "attention")),
            MathOp::ChunkedWy { .. } => Some((2, "chunked_wy")),
            MathOp::CausalConv1d { .. } => Some((3, "causal_conv1d")),
            MathOp::Contract { .. } => Some((4, "contract")),
            MathOp::Scatter { .. } => Some((5, "scatter")),
            MathOp::Reduce { .. } => Some((6, "reduce")),
            MathOp::Gather { .. } => Some((7, "gather")),
            _ => None,
        })
        .min()
        .map_or("pointwise/layout", |(_, s)| s)
}

#[cfg(test)]
#[test]
fn external_corpus() {
    let Some(dir) = std::env::var_os("VK_EXTERNAL_CORPUS_DIR") else {
        return;
    };
    let root = std::path::Path::new(&dir);
    let read = |name: &str| std::fs::read_to_string(root.join(name)).unwrap();
    let manifest: serde_json::Value = serde_json::from_str(&read("manifest.json")).unwrap();
    let kernels = manifest["kernels"].as_array().unwrap();
    assert!(!kernels.is_empty());
    // A separate benchmark observer owns the clock. The synthesizer and checker
    // need no time source. Each interval includes the observer pipe round trip.
    let mut observer = Command::new("python3")
        .args([
            "-u",
            "-c",
            "import sys,time\nfor _ in sys.stdin: print(time.perf_counter_ns())",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut pipe = observer.stdin.take().unwrap();
    let mut timestamps = BufReader::new(observer.stdout.take().unwrap()).lines();
    let mut mark = || {
        writeln!(pipe).unwrap();
        timestamps.next().unwrap().unwrap().parse::<u64>().unwrap()
    };
    let mut groups = BTreeMap::<_, (usize, usize, f64, f64)>::new();
    let (mut passed, mut sum, mut max) = (0usize, 0f64, 0f64);
    let mut obligations = 0;
    for row in kernels {
        let symbol = row["symbol"].as_str().unwrap();
        let ptx = read(&format!("{symbol}.ptx"));
        let spec: OpSpec = serde_json::from_str(&read(&format!("{symbol}.spec.json"))).unwrap();
        let launch = LaunchBinding::from_json_str(&read(&format!("{symbol}.launch.json"))).unwrap();
        let group = family(&spec);
        let start = mark();
        let verdict = synthesize_func_cert(&ptx, &spec, &launch)
            .and_then(|s| check_batch_func_cert(&s.cert).map_err(|e| format!("replay: {e:?}")));
        let ms = (mark() - start) as f64 / 1e6;
        let stats = groups.entry(group).or_default();
        stats.0 += usize::from(verdict.is_ok());
        stats.1 += 1;
        stats.2 += ms;
        stats.3 = stats.3.max(ms);
        passed += usize::from(verdict.is_ok());
        if let Ok(n) = &verdict {
            obligations += n;
        }
        sum += ms;
        max = max.max(ms);
        eprintln!("{symbol} {group} {ms:.3}ms {verdict:?}");
    }
    drop(pipe);
    assert!(observer.wait().unwrap().success());
    for (family, (ok, n, total, peak)) in groups {
        eprintln!(
            "{family}: {ok}/{n} PASS avg={:.3}ms max={peak:.3}ms",
            total / n as f64
        );
    }
    eprintln!(
        "{passed}/{} PASS avg={:.3}ms max={max:.3}ms obligations={obligations}",
        kernels.len(),
        sum / kernels.len() as f64
    );
}

#[cfg(test)]
fn case(math: serde_json::Value, body: &str) -> (String, OpSpec, LaunchBinding) {
    let spec: OpSpec = serde_json::from_value(json!({
        "op_name":"projection",
        "params":[
            {"kind":"buffer","name":"a","dtype":"f32","shape":["32"],"access":"in"},
            {"kind":"buffer","name":"b","dtype":"f32","shape":["32"],"access":"in"},
            {"kind":"buffer","name":"out","dtype":"f32","shape":["32"],"access":"out"}
        ],
        "numerics":{"mode":"exact_algebraic","min_acc_dtype":"f32"},
        "math":math
    }))
    .unwrap();
    let launch = serde_json::from_value(
        json!({"entry":"run","target_sm":"sm_120a","grid":["1","1","1"],"block":[32,1,1]}),
    )
    .unwrap();
    let ptx = format!(
        r#".version 8.7
.target sm_120a
.address_size 64
.visible .entry run(.param .u64 a, .param .u64 b, .param .u64 out) {{
.reg .u64 %rd<4>;
.reg .u32 %r<4>;
.reg .pred %p<2>;
.reg .f32 %f<10>;
ld.param.u64 %rd0, [a];
ld.param.u64 %rd1, [b];
ld.param.u64 %rd2, [out];
mov.u32 %r0, %tid.x;
mul.wide.u32 %rd3, %r0, 4;
add.u64 %rd0, %rd0, %rd3;
add.u64 %rd1, %rd1, %rd3;
add.u64 %rd2, %rd2, %rd3;
ld.global.f32 %f0, [%rd0];
ld.global.f32 %f1, [%rd1];
{body}
st.global.f32 [%rd2], %f2;
ret;
}}"#
    );
    (ptx, spec, launch)
}

fn replay(
    ptx: &str,
    spec: &OpSpec,
    launch: &LaunchBinding,
) -> Result<SynthesizedFunctional, String> {
    let s = synthesize_func_cert(ptx, spec, launch)?;
    check_batch_func_cert(&s.cert).map_err(|e| format!("functional replay: {e:?}"))?;
    Ok(s)
}

#[cfg(test)]
fn reject(ptx: &str, spec: &OpSpec, launch: &LaunchBinding) {
    let bad = synthesize_func_cert(ptx, spec, launch).unwrap();
    assert!(check_batch_func_cert(&bad.cert).is_err());
}

#[cfg(test)]
#[test]
fn subtraction_tracks_independent_load_bindings() {
    let (ptx, spec, launch) = case(
        json!([{"op":"pointwise","func":"sub","inputs":["a","b"],"out":"out"}]),
        "sub.f32 %f2, %f0, %f1;",
    );
    let s = replay(&ptx, &spec, &launch).unwrap();
    assert_eq!(s.output_stores_matched, 1);
    reject(
        &ptx.replace("%f2, %f0, %f1", "%f2, %f1, %f0"),
        &spec,
        &launch,
    );
    reject(&ptx.replace("[%rd0]", "[%rd0 + 4]"), &spec, &launch);
}

#[cfg(test)]
#[test]
fn counted_loop_uses_the_ptx_trip_count() {
    let (ptx, spec, launch) = case(
        json!([{"op":"pointwise","func":"scale","inputs":["a"],"const_f64":4.0,"out":"out"}]),
        "mov.u32 %r1, 0;
         mov.f32 %f2, 0f00000000;
         loop_head:
         setp.lt.u32 %p0, %r1, 4;
         @!%p0 bra done;
         add.f32 %f2, %f2, %f0;
         add.u32 %r1, %r1, 1;
         bra loop_head;
         done:",
    );
    replay(&ptx, &spec, &launch).unwrap();
    reject(&ptx.replace("%p0, %r1, 4", "%p0, %r1, 3"), &spec, &launch);
}

#[cfg(test)]
#[test]
fn silu_sign_is_not_an_uninterpreted_activation() {
    let (ptx, spec, launch) = case(
        json!([{"op":"pointwise","func":"silu","inputs":["a"],"out":"out"}]),
        "mul.f32 %f3, %f0, 0fbfb8aa3b;\nex2.approx.f32 %f4, %f3;\nadd.f32 %f5, %f4, 0f3f800000;\nrcp.rn.f32 %f6, %f5;\nmul.f32 %f2, %f0, %f6;",
    );
    replay(&ptx, &spec, &launch).unwrap();
    reject(&ptx.replace("0fbfb8aa3b", "0f3fb8aa3b"), &spec, &launch);
}

#[cfg(test)]
#[test]
fn rmsnorm_replay_rejects_changed_epsilon_and_missing_lane() {
    let mut body = "mul.f32 %f2, %f0, %f0;\n".to_owned();
    for d in [16, 8, 4, 2, 1] {
        body.push_str(&format!(
            "shfl.sync.bfly.b32 %f3, %f2, {d}, 31, 0xffffffff;\nadd.f32 %f2, %f2, %f3;\n"
        ));
    }
    body.push_str("fma.rn.f32 %f4, %f2, 0f3d000000, 0f35800000;\nrsqrt.approx.f32 %f5, %f4;\nmul.f32 %f2, %f0, %f5;");
    let (ptx, spec, launch) = case(
        json!([
            {"op":"reduce","input":"a","kind":"mean_sq","axis":0,"keepdims":true,"eps":0.00000095367431640625,"out":"variance"},
            {"op":"pointwise","func":"rsqrt","inputs":["variance"],"out":"inv"},
            {"op":"pointwise","func":"mul","inputs":["a","inv"],"out":"out"}
        ]),
        &body,
    );
    let mut s = replay(&ptx, &spec, &launch).unwrap();
    reject(&ptx.replace("0f35800000", "0f36000000"), &spec, &launch);
    let E::Binary(B::Mul, _, inv) = &mut s.cert.stores[0].lhs else {
        panic!()
    };
    let E::Unary(U::Rsqrt, variance) = inv.as_mut() else {
        panic!()
    };
    let E::Binary(B::Add, scaled, _) = variance.as_mut() else {
        panic!()
    };
    let E::Binary(B::Mul, sum, _) = scaled.as_mut() else {
        panic!()
    };
    let E::Binary(B::Add, half, _) = sum.as_ref() else {
        panic!()
    };
    **sum = dup_expr(half);
    assert!(check_batch_func_cert(&s.cert).is_err());
}

#[cfg(test)]
#[test]
fn topk_uses_the_lifted_tournament() {
    let (ptx, mut spec, mut launch) = case(
        json!([{"op":"top_k","input":"a","k":"1","out_values":"out"}]),
        "ld.global.f32 %f3, [%rd0 + 4];\nld.global.f32 %f4, [%rd0 + 8];\nld.global.f32 %f5, [%rd0 + 12];\nmax.f32 %f6, %f0, %f3;\nmax.f32 %f7, %f4, %f5;\nmax.f32 %f2, %f6, %f7;",
    );
    launch.block[0] = 1;
    for p in &mut spec.params {
        if let ParamSpec::Buffer { name, shape, .. } = p {
            shape[0] = if name == "out" { "1" } else { "4" }.into();
        }
    }
    let s = replay(&ptx, &spec, &launch).unwrap();
    assert_eq!(s.cert.specialized.len(), 1);
    reject(&ptx.replace("max.f32 %f7", "min.f32 %f7"), &spec, &launch);
}

#[cfg(test)]
#[test]
fn grouped_mma_rejects_reuse_of_the_previous_scale() {
    let (_, mut spec, _) = case(json!([]), "");
    for p in &mut spec.params[..2] {
        if let ParamSpec::Buffer { dtype, .. } = p {
            *dtype = SpecDType::Bf16;
        }
    }
    for name in ["sx", "sy"] {
        spec.params.push(
            serde_json::from_value(json!({
                "kind":"buffer", "name":name, "dtype":"f32", "shape":["2"], "access":"in"
            }))
            .unwrap(),
        );
    }
    let group = |i, rhs_scale| {
        let k = Index::var(DOT, 0).plus(16 * i).unwrap();
        let term = bin(
            B::Mul,
            idx(Index::load(0, k.clone())),
            idx(Index::load(1, k)),
        );
        let dot = Rc::new(Node::Reduce(B::Add, DOT, 16, term));
        let scales = bin(
            B::Mul,
            idx(Index::load(3, Index::num(i))),
            idx(Index::load(4, Index::num(rhs_scale))),
        );
        bin(B::Mul, dot, scales)
    };
    let batch = |rhs_scale| {
        let tree = bin(B::Add, group(0, 0), group(1, rhs_scale));
        BatchFuncCert {
            stores: vec![],
            specialized: vec![grouped::project(&spec, &tree).unwrap().unwrap()],
        }
    };
    assert!(check_batch_func_cert(&batch(1)).is_ok());
    assert!(check_batch_func_cert(&batch(0)).is_err());
}

#[cfg(test)]
#[test]
fn mma_fragment_loads_bind_both_async_sources() {
    let (_, mut spec, launch) = case(
        json!([{"op":"contract","lhs":"a","rhs":"b","transpose_rhs":true,"out":"out"}]),
        "",
    );
    for p in &mut spec.params {
        if let ParamSpec::Buffer {
            name, shape, dtype, ..
        } = p
        {
            *shape = vec!["16".into(), "16".into()];
            if name != "out" {
                *dtype = SpecDType::Bf16;
            }
        }
    }
    let ptx = r#".version 8.7
.target sm_120a
.address_size 64
.visible .entry run(.param .u64 a, .param .u64 b, .param .u64 out) {
.reg .u64 %rd<8>;
.reg .b32 %r<24>;
.reg .f32 %f<9>;
.shared .align 16 .b8 sa[512];
.shared .align 16 .b8 sb[512];
ld.param.u64 %rd0, [a];
ld.param.u64 %rd1, [b];
ld.param.u64 %rd2, [out];
mov.u32 %r0, %laneid;
mov.u32 %r1, sa;
mov.u32 %r2, sb;
mul.wide.u32 %rd3, %r0, 16;
add.u64 %rd4, %rd0, %rd3;
add.u64 %rd5, %rd1, %rd3;
mad.lo.u32 %r3, %r0, 16, %r1;
mad.lo.u32 %r4, %r0, 16, %r2;
cp.async.cg.shared.global [%r3], [%rd4], 16;
cp.async.cg.shared.global [%r4], [%rd5], 16;
cp.async.commit_group;
cp.async.wait_group 0;
bar.sync 0;
and.b32 %r5, %r0, 15;
shr.u32 %r6, %r0, 4;
shl.b32 %r7, %r6, 4;
mad.lo.u32 %r8, %r5, 32, %r7;
add.u32 %r9, %r1, %r8;
add.u32 %r10, %r2, %r8;
ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r11,%r12,%r13,%r14}, [%r9];
ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r15,%r16,%r17,%r18}, [%r10];
mov.f32 %f8, 0f00000000;
mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%f0,%f1,%f2,%f3}, {%r11,%r12,%r13,%r14}, {%r15,%r17}, {%f8,%f8,%f8,%f8};
mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%f4,%f5,%f6,%f7}, {%r11,%r12,%r13,%r14}, {%r16,%r18}, {%f8,%f8,%f8,%f8};
shr.u32 %r19, %r0, 2;
and.b32 %r20, %r0, 3;
mul.wide.u32 %rd6, %r19, 64;
mad.wide.u32 %rd7, %r20, 8, %rd6;
add.u64 %rd2, %rd2, %rd7;
st.global.v2.f32 [%rd2], {%f0,%f1};
st.global.v2.f32 [%rd2 + 512], {%f2,%f3};
st.global.v2.f32 [%rd2 + 32], {%f4,%f5};
st.global.v2.f32 [%rd2 + 544], {%f6,%f7};
ret;
}"#;
    let s = replay(ptx, &spec, &launch).unwrap();
    assert_eq!(s.output_stores_matched, 4);
    assert!(matches!(
        s.cert.stores[0].witness,
        FuncProof::LoopInvariant { n_iters: 16, .. }
    ));
    reject(&ptx.replace("[%rd5], 16;", "[%rd4], 16;"), &spec, &launch);
    assert!(replay(&ptx.replace("bar.sync 0;", ""), &spec, &launch).is_err());
}

#[cfg(test)]
#[test]
fn compact_reduction_requires_every_lane_and_load() {
    let op = B::Add;
    let elem = |lane| idx(Index::load(0, Index::num(lane)));
    let sum = |last| {
        (0..63)
            .map(elem)
            .chain([elem(last)])
            .reduce(|x, y| bin(op, x, y))
            .unwrap()
    };
    let target = Rc::new(Node::Reduce(
        op,
        32,
        64,
        idx(Index::load(0, Index::var(32, 64))),
    ));
    assert_eq!(fold::compact(&sum(63), &target), target);
    assert_ne!(fold::compact(&sum(62), &target), target);
}

#[cfg(test)]
#[test]
fn binary32_enclosure_is_not_an_exact_equality() {
    use verikernel_certified::func_dag::check_func_proof;
    let cert = binary32_literal(4, std::f64::consts::LN_2).unwrap();
    assert!(check_func_proof(&cert.lhs, &cert.rhs, &cert.witness));
    assert!(!check_func_proof(&cert.lhs, &cert.rhs, &FuncProof::CanonEq));
}

#[cfg(test)]
#[test]
fn typed_output_does_not_erase_intermediate_rounding() {
    let (ptx, spec, launch) = case(
        json!([{"op":"pointwise","func":"cast_f32","inputs":["a"],"out":"out"}]),
        "mov.f32 %f2, %f0;",
    );
    replay(&ptx, &spec, &launch).unwrap();
    let rounded = ptx.replace(
        "mov.f32 %f2, %f0;",
        "cvt.rni.s32.f32 %r1, %f0;\ncvt.rn.f32.u32 %f2, %r1;",
    );
    reject(&rounded, &spec, &launch);
}

#[cfg(test)]
#[test]
fn external_selection_and_recurrence_mutations() {
    let Some(dir) = std::env::var_os("VK_EXTERNAL_CORPUS_DIR") else {
        return;
    };
    let root = std::path::Path::new(&dir);
    let read = |name: &str| std::fs::read_to_string(root.join(name)).unwrap();
    let manifest: serde_json::Value = serde_json::from_str(&read("manifest.json")).unwrap();
    for row in manifest["kernels"].as_array().unwrap() {
        let symbol = row["symbol"].as_str().unwrap();
        let spec: OpSpec = serde_json::from_str(&read(&format!("{symbol}.spec.json"))).unwrap();
        let family = family(&spec);
        if !matches!(family, "attention" | "top_k" | "chunked_wy") {
            continue;
        }
        let text = read(&format!("{symbol}.ptx"));
        let launch = LaunchBinding::from_json_str(&read(&format!("{symbol}.launch.json"))).unwrap();
        let good = replay(&text, &spec, &launch).unwrap();
        let reject_change = |from: &str, to: &str| {
            let bad = text.replacen(from, to, 1);
            assert_ne!(text, bad);
            assert!(
                replay(&bad, &spec, &launch).is_err(),
                "{symbol}: accepted {from} -> {to}"
            );
        };
        if family == "attention" {
            assert_eq!(good.pv_weight_pack_sites.len(), 2);
            reject_change("div.rn.f32", "mul.rn.f32");
            reject_change("cp.async.wait_group 0;", "cp.async.wait_group 1;");
            reject_change("max.f32", "min.f32");
            if text.contains("lg2.approx.f32") {
                reject_change("0f3f317218", "0f3f317219");
            }
        } else if family == "chunked_wy" {
            reject_change("sub.f32", "add.f32");
            reject_change("fma.rn.f32", "fma.rm.f32");
            reject_change("bar.sync 0;", "");
        } else {
            reject_change("setp.gt.f32", "setp.ge.f32");
            if text.contains("xor.pred") {
                reject_change("xor.pred", "or.pred");
            }
            if text.contains("min.u32") {
                reject_change("min.u32", "max.u32");
            }
        }
    }
}
