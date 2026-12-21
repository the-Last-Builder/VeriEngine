//! A test interpreter for the public StepGraph wire subset used here.
//! Matrix products use serial FP32 arithmetic. The other actions run PTX.
use super::catalog::Entry;
use serde_json::Value;
use std::collections::BTreeMap;
use verikernel_sim::sim::{SimConfig, simulate_grid_traced};
use verimath_model::opspec::Access;

pub type Buffers = Vec<Vec<f32>>;
type Ptr = (usize, usize);
fn num(v: &Value) -> usize {
    usize::try_from(v.as_u64().unwrap()).unwrap()
}
fn list(v: &Value) -> &[Value] {
    v.as_array().unwrap()
}

pub fn dim(x: &Value, env: &[usize]) -> usize {
    rank_dim(x, env, 0)
}

fn rank_dim(x: &Value, env: &[usize], rank: usize) -> usize {
    if let Some(group) = x.get("Rank") {
        assert_eq!(group, 0);
        return rank;
    }
    if let Some(n) = x.get("Const") {
        return num(n);
    }
    if let Some(i) = x.get("Var").or_else(|| x.get("Param")) {
        return env[num(i)];
    }
    if let Some(a) = x.get("Mul") {
        return rank_dim(&a[0], env, rank) * rank_dim(&a[1], env, rank);
    }
    if let Some(a) = x.get("Add") {
        return rank_dim(&a[0], env, rank) + rank_dim(&a[1], env, rank);
    }
    if let Some(c) = x.get("Clamp") {
        return rank_dim(&c["expr"], env, rank)
            .saturating_sub(num(&c["start"]))
            .min(num(&c["len"]));
    }
    panic!("unrecognized dimension {x}");
}

pub fn count(b: &Value, env: &[usize]) -> usize {
    list(&b["shape"]).iter().map(|x| dim(x, env)).product()
}

struct Call<'a> {
    args: &'a [Value],
    vars: &'a [usize],
    dims: Vec<usize>,
    rank: usize,
    states: usize,
    locals: usize,
}

impl Call<'_> {
    fn ptr(&self, slice: &Value) -> Ptr {
        let r = &slice["resource"];
        let (buf, base) = if let Some(l) = r.get("Local") {
            (self.locals + num(l), 0)
        } else {
            let arg = &self.args[num(&r["Param"])];
            if let Some(b) = arg.get("Buffer") {
                (num(&b["buf"]), dim(&b["byte_offset"], self.vars))
            } else {
                let s = &arg["State"];
                (
                    self.states + num(&s["state"]),
                    dim(&s["byte_offset"], self.vars),
                )
            }
        };
        let offset = base + rank_dim(&slice["byte_offset"], &self.dims, self.rank);
        assert_eq!(offset % 4, 0);
        (buf, offset / 4)
    }

    fn gemm(&self, g: &Value, mem: &mut Buffers) {
        let (a, x) = self.ptr(&g["a"]);
        let (b, y) = self.ptr(&g["b"]);
        let (out, z) = self.ptr(&g["d"]);
        let [m, n, k] = ["m", "n", "k"].map(|i| dim(&g[i], &self.dims));
        assert_eq!(g["trans_a"], false);
        assert_eq!(g["accumulate"], false);
        let transpose = g["trans_b"].as_bool().unwrap();
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0f32;
                for p in 0..k {
                    let at = if transpose { j * k + p } else { p * n + j };
                    sum += mem[a][x + i * k + p] * mem[b][y + at];
                }
                assert!(sum.is_finite());
                mem[out][z + i * n + j] = sum;
            }
        }
    }

    fn launch(&self, k: &Value, entry: &Entry, mem: &mut Buffers) {
        let name = k["entry"].as_str().unwrap();
        let mut cfg = SimConfig {
            smem_bytes: 0,
            ..Default::default()
        };
        for axis in 0..3 {
            cfg.grid[axis] = u32::try_from(dim(&k["grid"][axis], &self.dims)).unwrap();
            cfg.block[axis] = u32::try_from(num(&k["block"][axis])).unwrap();
        }
        assert_eq!(&cfg.grid[1..], &[1, 1]);
        assert_eq!(&cfg.block[1..], &[1, 1]);
        let geometry = (cfg.grid[0], cfg.block[0]);
        let ports = entry
            .launches
            .get(&geometry)
            .unwrap_or_else(|| panic!("uncertified launch {name}{geometry:?}"));
        let params = &entry.module.entries[0].params;
        let args = list(&k["args"]);
        assert_eq!(params.len(), args.len(), "{name}");
        let mut bindings = BTreeMap::new();
        assert_eq!(ports.len(), args.len());
        let mut spans = Vec::new();
        for ((param, arg), port) in params.iter().zip(args).zip(ports) {
            let (id, offset) = self.ptr(&arg["Slice"]);
            let end = offset + port.elements;
            for &(prev, lo, hi) in &spans {
                assert!(
                    id != prev || end <= lo || hi <= offset,
                    "{name} aliases buffer {id}"
                );
            }
            spans.push((id, offset, end));
            let values = &mem[id][offset..end];
            if port.mode != Access::Out {
                for &v in values {
                    assert!(v.is_finite(), "{name} uninitialized input {id} at {offset}");
                    if let Some((min, max)) = port.range {
                        assert!(
                            (min..=max).contains(&f64::from(v)),
                            "{name} input {v} outside [{min},{max}]"
                        );
                    }
                }
            }
            let data = values.iter().flat_map(|x| x.to_le_bytes()).collect();
            cfg.buffers.insert(param.name.clone(), data);
            bindings.insert(param.name.clone(), (id, offset, port.mode));
        }
        let (output, trace) = simulate_grid_traced(&entry.module, name, &cfg)
            .unwrap_or_else(|e| panic!("{name} simulation failed {e:?}"));
        for access in trace.global_accesses {
            let (id, base, mode) = bindings[&access.buf_name];
            assert!(mode == Access::InOut || access.is_write == (mode == Access::Out));
            let offset = usize::try_from(access.byte_offset).unwrap();
            assert_eq!(access.access_bytes, 4);
            let index = base + offset / 4;
            if access.is_write {
                let data = &output.buffers[&access.buf_name][offset..offset + 4];
                mem[id][index] = f32::from_le_bytes(data.try_into().unwrap());
            }
            assert!(
                mem[id][index].is_finite(),
                "{name} uninitialized buffer {id}[{index}]"
            );
        }
    }
}

pub fn execute(
    graph: &Value,
    init: bool,
    entries: &BTreeMap<String, Entry>,
    vars: &[usize],
    mem: &mut Buffers,
) {
    let states = list(&graph["buffers"]).len();
    let locals = mem.len();
    for program in list(&graph["programs"]) {
        if (program["kind"] == "Init") != init {
            continue;
        }
        for call in list(&program["calls"]) {
            let op = &graph["ops"][num(&call["op"])];
            let args = list(&call["args"]);
            let dims = args
                .iter()
                .map(|a| a.get("Dim").map_or(0, |x| dim(x, vars)))
                .collect();
            let mut run = Call {
                rank: 0,
                args,
                vars,
                dims,
                states,
                locals,
            };
            for local in list(&op["locals"]) {
                mem.push(vec![f32::NAN; count(local, &run.dims)])
            }
            let mut partials = Vec::new();
            let collective = list(&op["launches"])
                .iter()
                .any(|s| s["action"]["Collective"].is_object());
            for spec in list(&op["launches"]) {
                let when = &spec["when"];
                if !when.is_null() {
                    let n = run.dims[num(&when["param"])];
                    if !(num(&when["min"])..=num(&when["max"])).contains(&n) {
                        continue;
                    }
                }
                let action = &spec["action"];
                if let Some(k) = action.get("Kernel") {
                    // Different modules can export the same entry name.
                    let module = &graph["modules"][num(&k["module"])];
                    let entry = &entries[module["sha256"].as_str().unwrap()];
                    assert_eq!(k["entry"], entry.module.entries[0].name);
                    if collective {
                        assert!(partials.is_empty());
                        for rank in 0..num(&graph["groups"][0]["size"]) {
                            run.rank = rank;
                            mem[locals][0] = f32::NAN;
                            run.launch(k, entry, mem);
                            partials.push(mem[locals][0]);
                        }
                    } else {
                        run.launch(k, entry, mem);
                    }
                } else if let Some(sum) = action.get("Collective") {
                    assert_eq!(sum["op"], "AllReduce");
                    assert_eq!(sum["group"], 0);
                    assert_eq!(dim(&sum["count"], &run.dims), 1);
                    assert_eq!(run.ptr(&sum["src"]), (locals, 0));
                    let (out, at) = run.ptr(&sum["dst"]);
                    mem[out][at] = partials.drain(..).reduce(|a, b| a + b).unwrap();
                } else {
                    run.gemm(&action["Gemm"], mem);
                }
            }
            assert!(partials.is_empty());
            mem.truncate(locals);
        }
    }
}
