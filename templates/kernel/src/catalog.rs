//! One checked artifact for each unique entry. Reusing an assembled
//! binary requires identical canonical PTX at every supported geometry.
use super::*;
use pointwise::*;
use std::{collections::BTreeMap, fs};
use verikernel::Submission;
use verikernel_check::{Verdict, verify};
use verikernel_cli::{PackageSpec, package_checked_kernel, sha256_hex};

struct Catalog<'a> {
    dir: &'a Path,
    target: TargetArch,
    entries: BTreeMap<String, (Vec<u8>, String, Vec<u64>)>,
}

impl Catalog<'_> {
    fn add(&mut self, name: &str, n: u64, submission: Result<Submission>) -> Result<()> {
        let kernel = submission.map_err(|e| format!("{name}[{n}] authoring: {e}"))?;
        let (s, p, l) = kernel.frames();
        let checked = match verify(s, p, l, None).verdict {
            Verdict::Pass(value) => value,
            Verdict::Inconclusive(e) => return Err(format!("{name}[{n}] inconclusive: {e:?}")),
            Verdict::Invalid(e) => return Err(format!("{name}[{n}] invalid: {e:?}")),
            Verdict::Fail(e) => return Err(format!("{name}[{n}] rejected: {e:?}")),
        };
        for (ext, data) in [("s", s), ("p", p), ("l", l)] {
            fs::write(self.dir.join(format!("frames/{name}-{n}.{ext}")), data)
                .map_err(|e| e.to_string())?;
        }
        if let Some((ptx, _, sizes)) = self.entries.get_mut(name) {
            if ptx.as_slice() != checked.emit() {
                return Err(format!("{name}[{n}] needs a size-specific entry"));
            }
            sizes.push(n);
            return Ok(());
        }
        let arch = target_arch_str(self.target);
        let mut spec = PackageSpec::new(
            name,
            name,
            self.dir,
            format!("kernels/build_kernels.sh {arch}"),
        );
        spec.candidate_out = Some(self.dir.join(format!("candidates/{name}.json")));
        let result =
            package_checked_kernel(&checked, &spec, None).map_err(|e| format!("{name}: {e}"))?;
        if result.entry != name || result.target_sm != arch {
            return Err(format!("{name} entry or architecture mismatch"));
        }
        self.entries.insert(
            name.to_owned(),
            (checked.emit().to_vec(), result.sha256, vec![n]),
        );
        Ok(())
    }

    fn finish(self) -> Result<()> {
        let arch = target_arch_str(self.target);
        let mut manifest = BTreeMap::new();
        for (name, (ptx, sha256, sizes)) in self.entries {
            manifest.insert(
                name,
                serde_json::json!({"target_sm":arch,"sha256":sha256,
                "ptx_sha256":sha256_hex(&ptx),"sizes":sizes}),
            );
        }
        let data = serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?;
        fs::write(self.dir.join("catalog.json"), data).map_err(|e| e.to_string())
    }
}

pub fn package(target: TargetArch, dir: &Path) -> Result<()> {
    fs::create_dir_all(dir.join("frames")).map_err(|e| e.to_string())?;
    let mut catalog = Catalog {
        target,
        dir,
        entries: BTreeMap::new(),
    };
    catalog.add("copy_one", 1, rows::copy_one(target))?;
    catalog.add("positions", 1, positions::table(target))?;
    catalog.add("average", 32, average(target))?;
    catalog.add("normalize", 32, normalize(target))?;
    catalog.add("unpack", 32, unpack(target))?;
    catalog.add("persist", 32, persist(target))?;
    macro_rules! add {
        ($n:expr, $($name:ident),+) => {
            $(catalog.add(stringify!($name),$n,$name::submit(target,$n))?;)+
        }
    }
    add!(1, inverse_seed, origin, advance);
    add!(32, quarter, zero, scale_gate, square_plus_one);
    for n in [1, 32] {
        add!(n, correction, multiply);
    }
    for n in [32, 64, 96, 128] {
        add!(
            n,
            one,
            scale_scores,
            exp_start,
            exp_seventh,
            exp_sixth,
            exp_fifth,
            exp_fourth,
            exp_third,
            exp_second,
            mul_add_one,
            square
        );
    }
    for count in 1..=64 {
        let n = count * 32;
        add!(n, half);
        catalog.add("copy_rows", n, rows::copy_rows(target, count))?;
        catalog.add("add_halves", n, rows::sum_rows(target, count, false))?;
        catalog.add("add_halves_reverse", n, rows::sum_rows(target, count, true))?;
    }
    catalog.finish()
}
