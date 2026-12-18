"""Cargo resolution fixtures for the shared workspace and package linkage audit."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from audit_core import audit_cuda_links


REGISTRY = "registry+https://github.com/rust-lang/crates.io-index"
CUDA_LINK = '#[link(name = "cuda")] unsafe extern "C" {}'
CUDA_BUILD = 'fn main() { println!("cargo:rustc-link-lib=cuda"); }'


class CudaLinkAudit(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        # A Cargo cache under target/ is not itself a crate's build output.
        self.base = Path(tmp.name) / "target" / "cache"
        self.graph = {
            "packages": [],
            "resolve": {"nodes": []},
            "workspace_members": ["app"],
        }
        self.package("app", None, ["local"])
        self.package("local", None, ["third-party"])
        self.package("third-party", REGISTRY, ["vstd"]).write_text(CUDA_LINK)
        self.package("unreachable", None, []).write_text(CUDA_LINK)

    def package(self, name, source, deps):
        directory = self.base / name
        directory.mkdir(parents=True)
        self.graph["packages"].append({
            "id": name, "name": name, "source": source,
            "manifest_path": str(directory / "Cargo.toml"),
        })
        self.graph["resolve"]["nodes"].append({
            "id": name, "deps": [{"pkg": dep} for dep in deps],
        })
        return directory / "lib.rs"

    def scan(self):
        failures = []
        audit_cuda_links(self.graph, "app", self.base, failures, set())
        return failures

    def test_build_directive_in_path_and_registry_vstd(self):
        self.package("vstd", REGISTRY, [])
        (self.base / "vstd/build.rs").write_text(CUDA_BUILD)
        for source in (REGISTRY, None):
            with self.subTest(source=source):
                self.graph["packages"][-1]["source"] = source
                self.assertEqual(self.scan(), [
                    "vstd/build.rs (vstd): forbidden build-time CUDA "
                    "`cargo:rustc-link-lib/arg` directive (runtime dlopen only)"
                ])

    def test_link_attributes_in_local_and_registry_support(self):
        macros = ["verus_builtin", "verus_builtin_macros", "verus_prettyplease",
                  "verus_state_machines_macros", "verus_syn"]
        self.package("vstd", REGISTRY, macros)
        for name in macros:
            self.package(name, REGISTRY, [])
        for name in ["local", "vstd", *macros]:
            (self.base / name / "lib.rs").write_text(CUDA_LINK)
        self.assertCountEqual(self.scan(), [
            f"{name}/lib.rs ({name}): forbidden build-time CUDA "
            "`#[link(...)]` attribute (runtime dlopen only)"
            for name in ["local", "vstd", *macros]
        ])

    def test_clean_links_and_out_of_scope_sources(self):
        self.package("vstd", REGISTRY, []).write_text('#[link(name = "m")] unsafe extern "C" {}')
        (self.base / "vstd/build.rs").write_text('fn main() { println!("cargo:rustc-link-lib=m"); }')
        (self.base / "vstd/target").mkdir()
        (self.base / "vstd/target/output.rs").write_text(CUDA_LINK)
        self.assertEqual(self.scan(), [])


if __name__ == "__main__":
    unittest.main()
