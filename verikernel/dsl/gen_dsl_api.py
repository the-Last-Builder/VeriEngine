#!/usr/bin/env python3
"""Compiler-backed public interface generator and structural gate for `verikernel`.

Generates and verifies `verikernel/dsl/PUBLIC_API.rs` directly from `rustdoc` JSON output
(stripping all implementation bodies and private details) for the single production
typed PTX authoring crate (`verikernel`).

Hard structural invariants enforced (fail-closed):
  1. `module_depth == 0`: zero `pub mod` items exported by `verikernel`.
  2. `top_level_types <= 47`: exported `structs + enums + traits + type_aliases <= 47`.
  3. `top_level_fns <= 2`: only the entry-point builders (`build`, `build_unverified`)
     are exported at crate root.
  4. `strict_closure`: every type referenced in any public field, variant, trait item,
     or method signature must belong to `std`/`core`/`alloc`, `verikernel`, or the
     authoring-boundary crates (`verimath`, `verikernel_format`, `verikernel_model`).
  5. `undocumented_items == 0`: every `verikernel`-owned exported item, public struct
     field, enum variant, and public inherent/trait method has a non-empty English first
     doc paragraph with zero `crate::` / `super::` / dangling `[`Type`]` intra-doc links.

Note: `Kernel` inherent method count is intentionally uncapped because each method
corresponds to a verified Hopper/Blackwell PTX instruction or canonical sequence.
"""

from __future__ import annotations

import difflib
import json
import os
import pathlib
import re
import subprocess
import sys


CRATE_PKG = "verikernel"
CRATE_NAME = "verikernel"
HEADER_REL = pathlib.Path("verikernel/dsl/PUBLIC_API.rs")
MAX_TOP_LEVEL_TYPES = 47
MAX_TOP_LEVEL_FNS = 2

TOPOLOGICAL_SECTIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "1. Entry Points, Launch & Submissions",
        (
            "build",
            "build_unverified",
            "Launch",
            "LaunchConfig",
            "Submission",
            "PtxPreview",
            "Error",
            "Result",
        ),
    ),
    (
        "2. Typed Kernel Builder, Control Flow & Observations",
        (
            "Kernel",
            "Def",
            "Reg",
            "LoopState",
            "Source",
            "SourceBank",
            "Hint",
            "HintSite",
            "TrackBuilder",
            "TrackExpr",
            "WgmmaAcc",
        ),
    ),
    (
        "3. Shared Memory, Barriers & TMA Transfers",
        (
            "SharedB8",
            "SharedArena",
            "SharedSlice",
            "Mbarrier",
            "MbarrierRing",
            "TensorMap",
            "TensorDescriptor",
        ),
    ),
    (
        "4. Re-exported Target, Register & Frame Types",
        (
            "TargetArch",
            "DimExpr",
            "CmpOp",
            "SwizzleKind",
            "SpecialReg",
            "Constant",
            "Pred",
            "Reg32",
            "Reg64",
            "RegF32",
            "Hints",
            "Represents",
            "HintScope",
            "TargetSlice",
            "ScopedRepresents",
            "ReadsFrom",
            "Projection",
            "TrackBinding",
            "Track",
            "OwnedTrack",
            "OwnedHints",
            "WireError",
            "EmitError",
        ),
    ),
)

ALLOWED_REEXPORT_CRATES = frozenset({"verikernel_format", "verikernel_model"})
ALLOWED_EXTERNAL_CLOSURE_CRATES = frozenset(
    {
        "std",
        "core",
        "alloc",
        "verimath",
        "verimath_model",
        "verikernel_format",
        "verikernel_model",
    }
)
ALLOWED_STD_FROM_NAMES = frozenset({"String", "str"})
ALLOWED_STD_DOC_NAMES = frozenset(
    {
        "AsRef",
        "Clone",
        "Copy",
        "Debug",
        "Default",
        "Display",
        "Eq",
        "Err",
        "Error",
        "FnMut",
        "FnOnce",
        "From",
        "Hash",
        "Into",
        "IntoIterator",
        "Iterator",
        "None",
        "Ok",
        "Option",
        "Ord",
        "Ordering",
        "PartialEq",
        "PartialOrd",
        "Result",
        "Self",
        "Send",
        "Some",
        "String",
        "Sync",
        "Vec",
    }
)
PRIMITIVE_DOC_NAMES = frozenset(
    {
        "bool",
        "char",
        "str",
        "u8",
        "u16",
        "u32",
        "u64",
        "u128",
        "usize",
        "i8",
        "i16",
        "i32",
        "i64",
        "i128",
        "isize",
        "f32",
        "f64",
    }
)
FORBIDDEN_DOC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("`crate::` internal path", re.compile(r"\bcrate::")),
    ("`super::` internal path", re.compile(r"\bsuper::")),
)
INTRA_DOC_LINK_RE = re.compile(r"\[`([^`]+)`\]")

SUMMARY_TRAITS = (
    "Clone",
    "Copy",
    "Debug",
    "Default",
    "Display",
    "Error",
    "Eq",
    "PartialEq",
    "Ord",
    "PartialOrd",
    "Hash",
    "Send",
    "Sync",
)
ITEM_KIND_RANK = {
    "trait": 0,
    "struct": 1,
    "enum": 2,
    "type_alias": 3,
    "constant": 4,
    "function": 5,
    "reexport": 6,
}


def default_repo_root() -> pathlib.Path:
    """Return the workspace root (parent of `verikernel/`)."""
    return pathlib.Path(__file__).resolve().parent.parent.parent


def run_rustdoc_json(repo_root: pathlib.Path) -> pathlib.Path:
    """Invoke `cargo doc --no-deps --offline --locked` with rustdoc JSON output for `verikernel`."""
    env = os.environ.copy()
    env["RUSTC_BOOTSTRAP"] = "1"
    env["RUSTDOCFLAGS"] = "-Z unstable-options --output-format json"

    raw_target = env.get("CARGO_TARGET_DIR")
    if raw_target:
        base_target = pathlib.Path(raw_target)
        if not base_target.is_absolute():
            base_target = (repo_root / base_target).resolve()
    else:
        base_target = repo_root / "target"
    # Isolate RUSTC_BOOTSTRAP=1 rustdoc artifacts from normal builds and from
    # `gen_public_api.py`'s `rustdoc-json` dir so both can run concurrently.
    target_dir = base_target / "rustdoc-json-dsl"
    env["CARGO_TARGET_DIR"] = str(target_dir)

    cmd = [
        "cargo",
        "doc",
        "--no-deps",
        "--offline",
        "--locked",
        "--manifest-path",
        str(repo_root / "Cargo.toml"),
        "-p",
        CRATE_PKG,
    ]
    proc = subprocess.run(cmd, cwd=repo_root, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        print(
            "VERIKERNEL PUBLIC API GENERATION FAILED: `cargo doc` (rustdoc JSON) failed:\n"
            f"{proc.stderr.strip()}",
            file=sys.stderr,
        )
        sys.exit(1)
    return target_dir / "doc" / f"{CRATE_NAME}.json"


class CrateDoc:
    """Indexed wrapper around a single crate's rustdoc JSON document."""

    def __init__(self, crate_name: str, data: dict):
        self.crate_name = crate_name
        self.data = data
        self.index: dict[str, dict] = data["index"]
        self.paths: dict[str, dict] = data["paths"]
        self.external_crates: dict[str, dict] = data.get("external_crates", {})

    def item(self, item_id: int | str) -> dict | None:
        return self.index.get(str(item_id))

    def resolve_path_info(self, item_id: int | str) -> tuple[str, tuple[str, ...], str] | None:
        pinfo = self.paths.get(str(item_id))
        if pinfo is None:
            return None
        cid = pinfo["crate_id"]
        if cid == 0:
            cname = self.crate_name
        else:
            ext = self.external_crates.get(str(cid))
            cname = ext["name"] if ext else f"crate_{cid}"
        return cname, tuple(pinfo["path"]), pinfo["kind"]


def first_doc_paragraph(docs: str | None) -> list[str]:
    """Extract the concise first paragraph of a rustdoc string."""
    if not docs:
        return []
    lines: list[str] = []
    for raw in docs.splitlines():
        stripped = raw.strip()
        if not stripped:
            if lines:
                break
            continue
        if stripped.startswith("```") or stripped.startswith("# "):
            break
        lines.append(stripped)
    return lines


class DslApiRenderer:
    """Renders `verikernel/dsl/PUBLIC_API.rs` and enforces structural & doc-hygiene invariants."""

    def __init__(self, crate: CrateDoc):
        self.crate = crate
        self.exported_keys: set[tuple[str, tuple[str, ...]]] = set()
        self.exported_short_names: set[str] = set()
        self.exported_members: dict[str, set[str]] = {}
        self.errors: list[str] = []

        self.module_count = 0
        self.type_count = 0
        self.struct_count = 0
        self.enum_count = 0
        self.trait_count = 0
        self.type_alias_count = 0
        self.reexport_count = 0
        self.free_fn_count = 0
        self.method_count = 0
        self.undocumented_count = 0

    def _short_path(self, path_str: str) -> str:
        return path_str.rsplit("::", 1)[-1]

    def _check_docs(
        self,
        docs: str | None,
        context: str,
        *,
        require_non_empty: bool = True,
        current_type: str | None = None,
    ) -> list[str]:
        para = first_doc_paragraph(docs)
        if require_non_empty and not para:
            self.undocumented_count += 1
            self.errors.append(f"{context}: missing required English doc comment")
            return []

        if docs and require_non_empty:
            for raw in docs.splitlines():
                line = raw.strip()
                if not line:
                    continue
                for label, pat in FORBIDDEN_DOC_PATTERNS:
                    if pat.search(line):
                        self.errors.append(
                            f"{context}: public doc contains forbidden {label}: `{line}`"
                        )
                for match in INTRA_DOC_LINK_RE.finditer(line):
                    self._check_intra_doc_link(match.group(1).strip(), context, current_type)
        return para

    def _check_intra_doc_link(
        self, target: str, context: str, current_type: str | None
    ) -> None:
        if not target:
            self.errors.append(f"{context}: empty intra-doc link ``[]``")
            return

        cleaned = target.split("<", 1)[0].split("(", 1)[0].strip()
        if cleaned.startswith("crate::") or cleaned.startswith("super::"):
            self.errors.append(
                f"{context}: intra-doc link `[`{target}`]` uses forbidden internal path"
            )
            return

        if cleaned.startswith(f"{CRATE_NAME}::"):
            cleaned = cleaned[len(CRATE_NAME) + 2 :]

        parts = [p for p in cleaned.split("::") if p]
        if not parts:
            self.errors.append(f"{context}: malformed intra-doc link `[`{target}`]`")
            return

        head = parts[0]
        if head == "Self":
            if len(parts) >= 2 and current_type is not None:
                member = parts[1]
                if member not in self.exported_members.get(current_type, set()):
                    self.errors.append(
                        f"{context}: intra-doc link `[`{target}`]` references unknown member "
                        f"`{current_type}::{member}`"
                    )
            return

        if head in PRIMITIVE_DOC_NAMES or head in ALLOWED_STD_DOC_NAMES:
            return

        if head in self.exported_short_names:
            if len(parts) >= 2:
                member = parts[1]
                if member not in self.exported_members.get(head, set()):
                    self.errors.append(
                        f"{context}: intra-doc link `[`{target}`]` references unknown member "
                        f"`{head}::{member}`"
                    )
            return

        if len(parts) == 1 and current_type is not None and head in self.exported_members.get(
            current_type, set()
        ):
            return

        self.errors.append(
            f"{context}: dangling intra-doc link `[`{target}`]` references unexported symbol `{head}`"
        )

    def _emit_doc_lines(
        self,
        docs: str | None,
        indent: str,
        context: str,
        out: list[str],
        *,
        require_non_empty: bool = True,
        current_type: str | None = None,
    ) -> None:
        for line in self._check_docs(
            docs, context, require_non_empty=require_non_empty, current_type=current_type
        ):
            out.append(f"{indent}/// {line}")

    def _check_path_ref(
        self, item_id: int | str, context: str
    ) -> tuple[str, tuple[str, ...], str] | None:
        pinfo = self.crate.resolve_path_info(item_id)
        if pinfo is None:
            return None
        target_crate, target_path, kind = pinfo
        if kind in ("primitive", "assoc_type", "assoc_const", "variant", "macro", "module"):
            return pinfo
        if target_crate == CRATE_NAME:
            if (target_crate, target_path) not in self.exported_keys:
                self.errors.append(
                    f"{context}: unexported internal type `{'::'.join(target_path)}` "
                    f"referenced in `{CRATE_NAME}` public signature"
                )
        elif target_crate not in ALLOWED_EXTERNAL_CLOSURE_CRATES:
            self.errors.append(
                f"{context}: external type `{'::'.join(target_path)}` from crate "
                f"`{target_crate}` leaked into `{CRATE_NAME}` public API"
            )
        return pinfo

    def render_generic_args(self, args: dict | None, context: str) -> str:
        if not args:
            return ""
        if "angle_bracketed" in args:
            ab = args["angle_bracketed"]
            parts: list[str] = []
            for a in ab.get("args", []):
                if "lifetime" in a:
                    parts.append(a["lifetime"])
                elif "type" in a:
                    parts.append(self.render_type(a["type"], context))
                elif "const" in a:
                    c = a["const"]
                    parts.append(c.get("value") or c.get("expr") or "_")
                elif "infer" in a:
                    parts.append("_")
            for c in ab.get("constraints", []):
                cname = c["name"]
                cargs = self.render_generic_args(c.get("args"), context)
                binding = c["binding"]
                if "equality" in binding:
                    eq = binding["equality"]
                    rhs = self.render_type(eq["type"], context) if "type" in eq else str(eq)
                    parts.append(f"{cname}{cargs} = {rhs}")
                elif "constraint" in binding:
                    bstr = self.render_bounds(binding["constraint"], context)
                    parts.append(f"{cname}{cargs}: {bstr}")
            return f"<{', '.join(parts)}>" if parts else ""
        if "parenthesized" in args:
            pa = args["parenthesized"]
            ins = ", ".join(self.render_type(t, context) for t in pa.get("inputs", []))
            out = pa.get("output")
            if out is not None:
                return f"({ins}) -> {self.render_type(out, context)}"
            return f"({ins})"
        return ""

    def render_path(self, p: dict, context: str) -> str:
        if "id" in p and p["id"] is not None:
            self._check_path_ref(p["id"], context)
        name = self._short_path(p["path"])
        args = self.render_generic_args(p.get("args"), context)
        return f"{name}{args}"

    def render_bound(self, b: dict, context: str) -> str:
        if "trait_bound" in b:
            tb = b["trait_bound"]
            mod = tb.get("modifier", "none")
            prefix = "?" if mod == "maybe" else ("~const " if mod == "maybe_const" else "")
            gp = tb.get("generic_params") or []
            for_lt = f"for<{', '.join(p['name'] for p in gp)}> " if gp else ""
            return f"{for_lt}{prefix}{self.render_path(tb['trait'], context)}"
        if "outlives" in b:
            return b["outlives"]
        if "use" in b:
            return f"use<{', '.join(b['use'])}>"
        return "_"

    def render_bounds(self, bounds: list[dict], context: str) -> str:
        return " + ".join(self.render_bound(b, context) for b in bounds)

    def render_type(self, ty: dict, context: str) -> str:
        if "resolved_path" in ty:
            return self.render_path(ty["resolved_path"], context)
        if "dyn_trait" in ty:
            dt = ty["dyn_trait"]
            parts: list[str] = []
            for poly in dt.get("traits", []):
                gp = poly.get("generic_params") or []
                for_lt = f"for<{', '.join(p['name'] for p in gp)}> " if gp else ""
                parts.append(f"{for_lt}{self.render_path(poly['trait'], context)}")
            if dt.get("lifetime"):
                parts.append(dt["lifetime"])
            return f"dyn {' + '.join(parts)}"
        if "generic" in ty:
            return ty["generic"]
        if "primitive" in ty:
            return ty["primitive"]
        if "function_pointer" in ty:
            fp = ty["function_pointer"]
            sig = fp["sig"]
            ins = ", ".join(self.render_type(t, context) for _, t in sig["inputs"])
            out = sig.get("output")
            ret = f" -> {self.render_type(out, context)}" if out is not None else ""
            return f"fn({ins}){ret}"
        if "tuple" in ty:
            elems = [self.render_type(t, context) for t in ty["tuple"]]
            if len(elems) == 1:
                return f"({elems[0]},)"
            return f"({', '.join(elems)})"
        if "slice" in ty:
            return f"[{self.render_type(ty['slice'], context)}]"
        if "array" in ty:
            arr = ty["array"]
            return f"[{self.render_type(arr['type'], context)}; {arr['len']}]"
        if "pat" in ty:
            return self.render_type(ty["pat"]["type"], context)
        if "impl_trait" in ty:
            return f"impl {self.render_bounds(ty['impl_trait'], context)}"
        if "infer" in ty:
            return "_"
        if "raw_pointer" in ty:
            rp = ty["raw_pointer"]
            mut = "mut" if rp["is_mutable"] else "const"
            return f"*{mut} {self.render_type(rp['type'], context)}"
        if "borrowed_ref" in ty:
            br = ty["borrowed_ref"]
            lt = f"{br['lifetime']} " if br.get("lifetime") else ""
            mut = "mut " if br["is_mutable"] else ""
            return f"&{lt}{mut}{self.render_type(br['type'], context)}"
        if "qualified_path" in ty:
            qp = ty["qualified_path"]
            self_ty = self.render_type(qp["self_type"], context)
            tr = qp.get("trait")
            args = self.render_generic_args(qp.get("args"), context)
            if tr and tr.get("path"):
                tr_str = self.render_path(tr, context)
                return f"<{self_ty} as {tr_str}>::{qp['name']}{args}"
            return f"{self_ty}::{qp['name']}{args}"
        return "_"

    def render_generics(self, generics: dict, context: str) -> tuple[str, str]:
        params: list[str] = []
        for p in generics.get("params", []):
            kind = p["kind"]
            if "lifetime" in kind:
                outlives = kind["lifetime"].get("outlives") or []
                suffix = f": {' + '.join(outlives)}" if outlives else ""
                params.append(f"{p['name']}{suffix}")
            elif "type" in kind:
                tk = kind["type"]
                if tk.get("is_synthetic"):
                    continue
                bounds = tk.get("bounds") or []
                bstr = f": {self.render_bounds(bounds, context)}" if bounds else ""
                dstr = (
                    f" = {self.render_type(tk['default'], context)}"
                    if tk.get("default") is not None
                    else ""
                )
                params.append(f"{p['name']}{bstr}{dstr}")
            elif "const" in kind:
                ck = kind["const"]
                tstr = self.render_type(ck["type"], context)
                dstr = f" = {ck['default']}" if ck.get("default") is not None else ""
                params.append(f"const {p['name']}: {tstr}{dstr}")
        g_str = f"<{', '.join(params)}>" if params else ""

        preds: list[str] = []
        for wp in generics.get("where_predicates", []):
            if "bound_predicate" in wp:
                bp = wp["bound_predicate"]
                tstr = self.render_type(bp["type"], context)
                bstr = self.render_bounds(bp["bounds"], context)
                if bstr:
                    preds.append(f"{tstr}: {bstr}")
            elif "lifetime_predicate" in wp:
                lp = wp["lifetime_predicate"]
                if lp.get("outlives"):
                    preds.append(f"{lp['lifetime']}: {' + '.join(lp['outlives'])}")
            elif "eq_predicate" in wp:
                ep = wp["eq_predicate"]
                lhs = self.render_type(ep["lhs"], context)
                rhs_d = ep["rhs"]
                rhs = (
                    self.render_type(rhs_d["type"], context)
                    if "type" in rhs_d
                    else str(rhs_d)
                )
                preds.append(f"{lhs} = {rhs}")
        w_str = f" where {', '.join(preds)}" if preds else ""
        return g_str, w_str

    def render_fn_sig(self, name: str, fn_item: dict, context: str, *, is_pub: bool) -> str:
        fn = fn_item["inner"]["function"]
        hdr = fn["header"]
        quals: list[str] = []
        if is_pub:
            quals.append("pub")
        if hdr.get("is_const"):
            quals.append("const")
        if hdr.get("is_async"):
            quals.append("async")
        if hdr.get("is_unsafe"):
            quals.append("unsafe")
        g_str, w_str = self.render_generics(fn["generics"], context)
        inputs: list[str] = []
        for idx, (pname, pty) in enumerate(fn["sig"]["inputs"]):
            if idx == 0 and pname == "self":
                if pty == {"generic": "Self"}:
                    inputs.append("self")
                    continue
                if "borrowed_ref" in pty and pty["borrowed_ref"]["type"] == {"generic": "Self"}:
                    br = pty["borrowed_ref"]
                    lt = f"{br['lifetime']} " if br.get("lifetime") else ""
                    mut = "mut " if br["is_mutable"] else ""
                    inputs.append(f"&{lt}{mut}self")
                    continue
            inputs.append(f"{pname}: {self.render_type(pty, context)}")
        out_ty = fn["sig"].get("output")
        ret = f" -> {self.render_type(out_ty, context)}" if out_ty is not None else ""
        prefix = f"{' '.join(quals)} " if quals else ""
        return f"{prefix}fn {name}{g_str}({', '.join(inputs)}){ret}{w_str};"

    def collect_trait_summary(self, impl_ids: list[int]) -> list[str]:
        found: set[str] = set()
        for iid in impl_ids:
            imp_item = self.crate.item(iid)
            if imp_item is None or "impl" not in imp_item["inner"]:
                continue
            imp = imp_item["inner"]["impl"]
            if imp.get("is_negative"):
                continue
            tr = imp.get("trait")
            if tr is None:
                continue
            tname = self._short_path(tr["path"])
            if tname in SUMMARY_TRAITS:
                found.add(tname)
        return [t for t in SUMMARY_TRAITS if t in found]

    def _type_is_visible_for_from(self, ty: dict) -> bool:
        if "primitive" in ty or "generic" in ty:
            return True
        if "borrowed_ref" in ty:
            return self._type_is_visible_for_from(ty["borrowed_ref"]["type"])
        if "slice" in ty:
            return self._type_is_visible_for_from(ty["slice"])
        if "array" in ty:
            return self._type_is_visible_for_from(ty["array"]["type"])
        if "tuple" in ty:
            return all(self._type_is_visible_for_from(t) for t in ty["tuple"])
        if "resolved_path" in ty:
            rp = ty["resolved_path"]
            if rp.get("id") is None:
                return False
            pinfo = self.crate.resolve_path_info(rp["id"])
            if pinfo is None:
                return False
            tcrate, tpath, _ = pinfo
            ok_root = (tcrate, tpath) in self.exported_keys or (
                tcrate in ALLOWED_EXTERNAL_CLOSURE_CRATES and tpath[-1] in ALLOWED_STD_FROM_NAMES
            )
            if not ok_root:
                return False
            args = rp.get("args")
            if args and "angle_bracketed" in args:
                for a in args["angle_bracketed"].get("args", []):
                    if "type" in a and not self._type_is_visible_for_from(a["type"]):
                        return False
            return True
        return False

    def render_key_trait_impls(
        self,
        item: dict,
        type_name: str,
        impl_ids: list[int],
        out: list[str],
    ) -> None:
        self_pinfo = self.crate.resolve_path_info(item["id"])
        self_key = (self_pinfo[0], self_pinfo[1]) if self_pinfo is not None else None
        rendered: list[tuple[int, str]] = []
        seen_lines: set[str] = set()
        for iid in impl_ids:
            imp_item = self.crate.item(iid)
            if imp_item is None or "impl" not in imp_item["inner"]:
                continue
            imp = imp_item["inner"]["impl"]
            if imp.get("is_negative") or imp.get("is_synthetic") or imp.get("blanket_impl") is not None:
                continue
            for_ty = imp.get("for")
            if self_key is not None and isinstance(for_ty, dict) and "resolved_path" in for_ty:
                fp_id = for_ty["resolved_path"].get("id")
                fp_info = self.crate.resolve_path_info(fp_id) if fp_id is not None else None
                if fp_info is not None and (fp_info[0], fp_info[1]) != self_key:
                    continue
            tr = imp.get("trait")
            if tr is None or tr.get("id") is None:
                continue
            tr_pinfo = self.crate.resolve_path_info(tr["id"])
            if tr_pinfo is None:
                continue
            tr_crate, tr_path, _ = tr_pinfo
            tr_short = tr_path[-1]

            rank: int | None = None
            if (tr_crate, tr_path) in self.exported_keys:
                rank = 0
            elif tr_crate in {"std", "core", "alloc"} and tr_short == "From":
                ab = (tr.get("args") or {}).get("angle_bracketed") or {}
                targs = [a["type"] for a in ab.get("args", []) if "type" in a]
                if len(targs) == 1 and self._type_is_visible_for_from(targs[0]):
                    rank = 1

            if rank is None:
                continue

            ctx = f"{type_name} as {tr_short}"
            g_str, w_str = self.render_generics(imp.get("generics", {}), ctx)
            tr_str = self.render_path(tr, ctx)
            target_str = self.render_type(for_ty, ctx) if for_ty is not None else type_name

            assoc_types: list[str] = []
            for mid in imp.get("items", []):
                mitem = self.crate.item(mid)
                if mitem is None or "assoc_type" not in mitem["inner"]:
                    continue
                at = mitem["inner"]["assoc_type"]
                if at.get("type") is None:
                    continue
                at_name = mitem.get("name") or ""
                ag_str, aw_str = self.render_generics(at.get("generics", {}), ctx)
                rhs = self.render_type(at["type"], ctx)
                assoc_types.append(f"type {at_name}{ag_str}{aw_str} = {rhs};")

            if assoc_types:
                line = f"impl{g_str} {tr_str} for {target_str}{w_str} {{ {' '.join(assoc_types)} }}"
            else:
                line = f"impl{g_str} {tr_str} for {target_str}{w_str} {{}}"

            if line not in seen_lines:
                seen_lines.add(line)
                rendered.append((rank, line))

        rendered.sort(key=lambda pair: (pair[0], pair[1]))
        for _, line in rendered:
            out.append(line)

    def render_inherent_impls(
        self,
        type_name: str,
        impl_ids: list[int],
        out: list[str],
        *,
        require_docs: bool,
    ) -> None:
        groups: dict[str, list[tuple[str, str | None, str]]] = {}
        group_order: list[str] = []
        for iid in impl_ids:
            imp_item = self.crate.item(iid)
            if imp_item is None or "impl" not in imp_item["inner"]:
                continue
            imp = imp_item["inner"]["impl"]
            if imp.get("trait") is not None:
                continue
            g_str, w_str = self.render_generics(imp.get("generics", {}), type_name)
            for_ty = imp.get("for")
            target_str = self.render_type(for_ty, type_name) if for_ty is not None else type_name
            header = f"impl{g_str} {target_str}{w_str}"
            for mid in imp.get("items", []):
                mitem = self.crate.item(mid)
                if mitem is None or mitem.get("visibility") != "public":
                    continue
                minner = mitem["inner"]
                mname = mitem.get("name") or ""
                ctx = f"{type_name}::{mname}"
                if "function" in minner:
                    self.method_count += 1
                    sig = self.render_fn_sig(mname, mitem, ctx, is_pub=True)
                    entry = (mname, mitem.get("docs"), sig)
                elif "assoc_const" in minner:
                    ac = minner["assoc_const"]
                    tstr = self.render_type(ac["type"], ctx)
                    val = f" = {ac['value']}" if ac.get("value") else ""
                    entry = (mname, mitem.get("docs"), f"pub const {mname}: {tstr}{val};")
                else:
                    continue
                if header not in groups:
                    groups[header] = []
                    group_order.append(header)
                groups[header].append(entry)

        for header in group_order:
            out.append(f"{header} {{")
            for mname, mdocs, sig in groups[header]:
                self._emit_doc_lines(
                    mdocs,
                    "    ",
                    f"{type_name}::{mname}",
                    out,
                    require_non_empty=require_docs,
                    current_type=type_name,
                )
                out.append(f"    {sig}")
            out.append("}")

    def _collect_root_exports(self, root_item: dict) -> list[tuple[str, str, dict, bool]]:
        """Collect all public root exports as `(export_name, kind, item, owned_by_crate)`."""
        resolved: list[tuple[str, str, dict, bool]] = []
        seen: set[tuple[str, str]] = set()

        for child_id in root_item["inner"]["module"]["items"]:
            child = self.crate.item(child_id)
            if child is None or child.get("visibility") != "public":
                continue
            inner = child["inner"]

            if "use" not in inner:
                kind = next(iter(inner.keys()))
                name = child.get("name") or ""
                if kind == "module":
                    self.module_count += 1
                    self.errors.append(
                        f"module_depth violation: exported `pub mod {name}` is forbidden "
                        f"in `{CRATE_NAME}` (must remain flat with module_depth == 0)"
                    )
                    continue
                key = (name, kind)
                if key not in seen:
                    seen.add(key)
                    pinfo = self.crate.resolve_path_info(child_id)
                    if pinfo is not None:
                        self.exported_keys.add((pinfo[0], pinfo[1]))
                    self.exported_short_names.add(name)
                    resolved.append((name, kind, child, True))
                continue

            use_info = inner["use"]
            if use_info.get("is_glob"):
                self.errors.append(
                    f"glob re-export `pub use {use_info.get('source', '*')}::*` is forbidden "
                    f"at `{CRATE_NAME}` crate root"
                )
                continue
            target_id = use_info.get("id")
            if target_id is None:
                continue
            pinfo = self.crate.resolve_path_info(target_id)
            if pinfo is None:
                continue
            def_crate_name, def_path, kind = pinfo
            export_name = use_info["name"]
            if kind == "module":
                self.module_count += 1
                self.errors.append(
                    f"module_depth violation: re-exported `pub mod {export_name}` is forbidden "
                    f"in `{CRATE_NAME}` (must remain flat with module_depth == 0)"
                )
                continue
            if def_crate_name != CRATE_NAME and def_crate_name not in ALLOWED_REEXPORT_CRATES:
                self.errors.append(
                    f"re-export `{export_name}` points outside allowed crates to "
                    f"`{def_crate_name}::{'::'.join(def_path)}`"
                )
                continue
            owned = def_crate_name == CRATE_NAME
            def_item = self.crate.item(target_id)
            if def_item is None:
                if owned:
                    self.errors.append(
                        f"could not locate target item for re-export `{export_name}` "
                        f"(`{'::'.join(def_path)}`)"
                    )
                    continue
                dedup_key = (export_name, "reexport")
                if dedup_key in seen:
                    continue
                seen.add(dedup_key)
                self.exported_keys.add((def_crate_name, def_path))
                self.exported_short_names.add(export_name)
                resolved.append(
                    (
                        export_name,
                        "reexport",
                        {
                            "source": use_info.get("source") or "::".join(def_path),
                            "crate": def_crate_name,
                            "path": def_path,
                            "orig_kind": kind,
                        },
                        False,
                    )
                )
                continue
            actual_kind = next(iter(def_item["inner"].keys()))
            dedup_key = (export_name, actual_kind)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            self.exported_keys.add((def_crate_name, def_path))
            self.exported_short_names.add(export_name)
            resolved.append((export_name, actual_kind, def_item, owned))

        for export_name, kind, item, _ in resolved:
            members: set[str] = set()
            if kind == "reexport":
                self.exported_members[export_name] = members
                continue
            inner = item["inner"]
            if kind == "struct":
                st = inner["struct"]
                sk = st["kind"]
                if isinstance(sk, dict) and "plain" in sk:
                    for fid in sk["plain"]["fields"]:
                        fitem = self.crate.item(fid)
                        if fitem is not None and fitem.get("name"):
                            members.add(fitem["name"])
                for iid in st.get("impls", []):
                    imp_item = self.crate.item(iid)
                    if imp_item is None or "impl" not in imp_item["inner"]:
                        continue
                    imp = imp_item["inner"]["impl"]
                    if imp.get("trait") is not None:
                        continue
                    for mid in imp.get("items", []):
                        mitem = self.crate.item(mid)
                        if mitem is not None and mitem.get("visibility") == "public" and mitem.get("name"):
                            members.add(mitem["name"])
            elif kind == "enum":
                en = inner["enum"]
                for vid in en["variants"]:
                    vitem = self.crate.item(vid)
                    if vitem is not None and vitem.get("name"):
                        members.add(vitem["name"])
                for iid in en.get("impls", []):
                    imp_item = self.crate.item(iid)
                    if imp_item is None or "impl" not in imp_item["inner"]:
                        continue
                    imp = imp_item["inner"]["impl"]
                    if imp.get("trait") is not None:
                        continue
                    for mid in imp.get("items", []):
                        mitem = self.crate.item(mid)
                        if mitem is not None and mitem.get("visibility") == "public" and mitem.get("name"):
                            members.add(mitem["name"])
            elif kind == "trait":
                for tid in inner["trait"].get("items", []):
                    titem = self.crate.item(tid)
                    if titem is not None and titem.get("name"):
                        members.add(titem["name"])
            self.exported_members[export_name] = members

        for export_name, kind, _, _ in resolved:
            if kind == "struct":
                self.struct_count += 1
                self.type_count += 1
            elif kind == "enum":
                self.enum_count += 1
                self.type_count += 1
            elif kind == "trait":
                self.trait_count += 1
                self.type_count += 1
            elif kind == "type_alias":
                self.type_alias_count += 1
                self.type_count += 1
            elif kind == "reexport":
                self.reexport_count += 1
                self.type_count += 1
            elif kind == "function":
                self.free_fn_count += 1

        if self.free_fn_count > MAX_TOP_LEVEL_FNS:
            self.errors.append(
                f"top_level_fns violation: `{CRATE_NAME}` exports {self.free_fn_count} free "
                f"functions (maximum allowed: {MAX_TOP_LEVEL_FNS})"
            )

        if self.type_count > MAX_TOP_LEVEL_TYPES:
            self.errors.append(
                f"top_level_types violation: `{CRATE_NAME}` exports {self.type_count} top-level "
                f"types (maximum allowed: {MAX_TOP_LEVEL_TYPES})"
            )

        return resolved

    def render_item(
        self, export_name: str, kind: str, item: dict, owned: bool, out: list[str]
    ) -> None:
        if kind == "reexport":
            out.append(f"pub use {item['source']};")
            return

        inner = item["inner"]
        ctx_prefix = f"{CRATE_NAME}::{export_name}"
        self._emit_doc_lines(
            item.get("docs"),
            "",
            ctx_prefix,
            out,
            require_non_empty=owned,
            current_type=export_name,
        )

        if kind == "struct":
            st = inner["struct"]
            impl_ids = st.get("impls", [])
            traits = self.collect_trait_summary(impl_ids)
            if traits:
                out.append(f"// traits: {', '.join(traits)}")
            if "non_exhaustive" in item.get("attrs", []):
                out.append("#[non_exhaustive]")
            g_str, w_str = self.render_generics(st["generics"], export_name)
            sk = st["kind"]
            if sk == "unit":
                out.append(f"pub struct {export_name}{g_str}{w_str};")
            elif "tuple" in sk:
                elems: list[str] = []
                for idx, fid in enumerate(sk["tuple"]):
                    if fid is None:
                        elems.append("/* private */")
                    else:
                        fitem = self.crate.item(fid)
                        assert fitem is not None
                        self._check_docs(
                            fitem.get("docs"),
                            f"{export_name}.{idx}",
                            require_non_empty=owned,
                            current_type=export_name,
                        )
                        fty = self.render_type(
                            fitem["inner"]["struct_field"], f"{export_name}.{idx}"
                        )
                        elems.append(f"pub {fty}")
                out.append(f"pub struct {export_name}{g_str}({', '.join(elems)}){w_str};")
            elif "plain" in sk:
                plain = sk["plain"]
                fields = plain["fields"]
                stripped = plain.get("has_stripped_fields", False)
                if not fields and stripped:
                    out.append(f"pub struct {export_name}{g_str}{w_str} {{ /* opaque */ }}")
                elif not fields:
                    out.append(f"pub struct {export_name}{g_str}{w_str} {{}}")
                else:
                    out.append(f"pub struct {export_name}{g_str}{w_str} {{")
                    for fid in fields:
                        fitem = self.crate.item(fid)
                        if fitem is None:
                            continue
                        fname = fitem["name"]
                        fctx = f"{export_name}.{fname}"
                        self._emit_doc_lines(
                            fitem.get("docs"),
                            "    ",
                            fctx,
                            out,
                            require_non_empty=owned,
                            current_type=export_name,
                        )
                        fty = self.render_type(fitem["inner"]["struct_field"], fctx)
                        out.append(f"    pub {fname}: {fty},")
                    if stripped:
                        out.append("    // ... private fields")
                    out.append("}")
            self.render_inherent_impls(export_name, impl_ids, out, require_docs=owned)
            self.render_key_trait_impls(item, export_name, impl_ids, out)

        elif kind == "enum":
            en = inner["enum"]
            impl_ids = en.get("impls", [])
            traits = self.collect_trait_summary(impl_ids)
            if traits:
                out.append(f"// traits: {', '.join(traits)}")
            if "non_exhaustive" in item.get("attrs", []):
                out.append("#[non_exhaustive]")
            g_str, w_str = self.render_generics(en["generics"], export_name)
            out.append(f"pub enum {export_name}{g_str}{w_str} {{")
            for vid in en["variants"]:
                vitem = self.crate.item(vid)
                if vitem is None:
                    continue
                vname = vitem["name"]
                vctx = f"{export_name}::{vname}"
                self._emit_doc_lines(
                    vitem.get("docs"),
                    "    ",
                    vctx,
                    out,
                    require_non_empty=owned,
                    current_type=export_name,
                )
                vinfo = vitem["inner"]["variant"]
                vk = vinfo["kind"]
                disc = vinfo.get("discriminant")
                disc_str = f" = {disc['expr']}" if disc and disc.get("expr") else ""
                if vk == "plain":
                    out.append(f"    {vname}{disc_str},")
                elif "tuple" in vk:
                    elems = []
                    for fid in vk["tuple"]:
                        if fid is None:
                            elems.append("/* private */")
                        else:
                            fitem = self.crate.item(fid)
                            assert fitem is not None
                            elems.append(self.render_type(fitem["inner"]["struct_field"], vctx))
                    out.append(f"    {vname}({', '.join(elems)}),")
                elif "struct" in vk:
                    out.append(f"    {vname} {{")
                    for fid in vk["struct"]["fields"]:
                        fitem = self.crate.item(fid)
                        if fitem is None:
                            continue
                        fname = fitem["name"]
                        fctx = f"{vctx}.{fname}"
                        self._emit_doc_lines(
                            fitem.get("docs"),
                            "        ",
                            fctx,
                            out,
                            require_non_empty=owned,
                            current_type=export_name,
                        )
                        fty = self.render_type(fitem["inner"]["struct_field"], fctx)
                        out.append(f"        {fname}: {fty},")
                    out.append("    },")
            out.append("}")
            self.render_inherent_impls(export_name, impl_ids, out, require_docs=owned)
            self.render_key_trait_impls(item, export_name, impl_ids, out)

        elif kind == "trait":
            tr = inner["trait"]
            g_str, w_str = self.render_generics(tr["generics"], export_name)
            bounds = tr.get("bounds") or []
            super_str = f": {self.render_bounds(bounds, export_name)}" if bounds else ""
            unsafe_kw = "unsafe " if tr.get("is_unsafe") else ""
            out.append(f"pub {unsafe_kw}trait {export_name}{g_str}{super_str}{w_str} {{")
            for tid in tr.get("items", []):
                titem = self.crate.item(tid)
                if titem is None:
                    continue
                tinner = titem["inner"]
                tname = titem.get("name") or ""
                ctx = f"{export_name}::{tname}"
                if "assoc_type" in tinner:
                    at = tinner["assoc_type"]
                    ag_str, aw_str = self.render_generics(at.get("generics", {}), ctx)
                    ab = at.get("bounds") or []
                    bstr = f": {self.render_bounds(ab, ctx)}" if ab else ""
                    self._emit_doc_lines(
                        titem.get("docs"),
                        "    ",
                        ctx,
                        out,
                        require_non_empty=owned,
                        current_type=export_name,
                    )
                    out.append(f"    type {tname}{ag_str}{bstr}{aw_str};")
                elif "function" in tinner:
                    self.method_count += 1
                    self._emit_doc_lines(
                        titem.get("docs"),
                        "    ",
                        ctx,
                        out,
                        require_non_empty=owned,
                        current_type=export_name,
                    )
                    sig = self.render_fn_sig(tname, titem, ctx, is_pub=False)
                    out.append(f"    {sig}")
            out.append("}")

        elif kind == "type_alias":
            ta = inner["type_alias"]
            g_str, w_str = self.render_generics(ta["generics"], export_name)
            rhs = self.render_type(ta["type"], export_name)
            out.append(f"pub type {export_name}{g_str}{w_str} = {rhs};")

        elif kind == "constant":
            co = inner["constant"]
            tstr = self.render_type(co["type"], export_name)
            val = co["const"].get("value") or co["const"].get("expr")
            if val:
                out.append(f"pub const {export_name}: {tstr} = {val};")
            else:
                out.append(f"pub const {export_name}: {tstr};")

        elif kind == "function":
            sig = self.render_fn_sig(export_name, item, export_name, is_pub=True)
            out.append(sig)

    def render(self) -> str:
        root_item = self.crate.item(self.crate.data["root"])
        assert root_item is not None

        exports = self._collect_root_exports(root_item)
        by_name: dict[str, tuple[str, str, dict, bool]] = {
            export_name: (export_name, kind, item, owned)
            for export_name, kind, item, owned in exports
        }

        self._check_docs(root_item.get("docs"), CRATE_NAME)

        out: list[str] = [
            f"// AUTO-GENERATED PUBLIC INTERFACE HEADER for `{CRATE_PKG}` (`verikernel/dsl`) — DO NOT EDIT MANUALLY.",
            "// Regenerate via `python3 verikernel/dsl/gen_dsl_api.py write`.",
            "// Verified byte-for-byte in CI by `verikernel/scripts/audit-tcb.sh` against `rustdoc` JSON.",
            "//",
            "// Production lifetime-branded typed PTX authoring API for NVIDIA Hopper (`sm_90`/`sm_90a`) and Blackwell (`sm_120`/`sm_120a`).",
            "// Every exported type, field, variant, trait summary, and method signature is extracted",
            "// directly from `rustdoc` JSON with all implementation bodies stripped.",
            "",
        ]

        emitted: set[str] = set()
        sections_to_render: list[tuple[str, list[tuple[str, str, dict, bool]]]] = []
        for title, ordered_names in TOPOLOGICAL_SECTIONS:
            items: list[tuple[str, str, dict, bool]] = []
            for name in ordered_names:
                if name in by_name:
                    items.append(by_name[name])
                    emitted.add(name)
            if items:
                sections_to_render.append((title, items))

        remaining = [entry for name, entry in by_name.items() if name not in emitted]
        if remaining:
            remaining.sort(key=lambda r: (ITEM_KIND_RANK.get(r[1], 99), r[0]))
            sections_to_render.append(("5. Additional Exported Items", remaining))

        for sec_idx, (title, items) in enumerate(sections_to_render):
            if sec_idx > 0:
                out.append("")
            out.append("// ============================================================================")
            out.append(f"// {title}")
            out.append("// ============================================================================")
            out.append("")
            for item_idx, (export_name, kind, item, owned) in enumerate(items):
                if item_idx > 0:
                    out.append("")
                self.render_item(export_name, kind, item, owned, out)

        out.append("")
        return "\n".join(out)

    def summary_stats(self, content: str) -> str:
        line_count = len(content.splitlines())
        parts: list[str] = []
        if self.struct_count:
            parts.append(f"{self.struct_count} structs")
        if self.enum_count:
            parts.append(f"{self.enum_count} enums")
        if self.trait_count:
            parts.append(f"{self.trait_count} traits")
        if self.type_alias_count:
            parts.append(f"{self.type_alias_count} type aliases")
        if self.reexport_count:
            parts.append(f"{self.reexport_count} re-exports")
        breakdown = ", ".join(parts)
        return (
            f"{self.type_count} types ({breakdown}), "
            f"{self.method_count} public methods, "
            f"{self.module_count} pub mods, "
            f"{self.free_fn_count} free fns, "
            f"{self.undocumented_count} undocumented, "
            f"{line_count} lines"
        )


def main(argv: list[str]) -> int:
    if len(argv) not in (2, 3) or argv[1] not in ("write", "check"):
        print(
            "Usage:\n"
            "  gen_dsl_api.py write [repo-root]\n"
            "  gen_dsl_api.py check [repo-root]",
            file=sys.stderr,
        )
        return 2

    mode = argv[1]
    repo_root = (
        pathlib.Path(argv[2]).resolve() if len(argv) == 3 else default_repo_root()
    )

    jpath = run_rustdoc_json(repo_root)
    if not jpath.is_file():
        print(
            f"VERIKERNEL PUBLIC API GENERATION FAILED: missing rustdoc JSON `{jpath}`",
            file=sys.stderr,
        )
        return 1

    crate = CrateDoc(CRATE_NAME, json.loads(jpath.read_text(encoding="utf-8")))
    renderer = DslApiRenderer(crate)
    content = renderer.render()

    if renderer.errors:
        print("VERIKERNEL PUBLIC API INVARIANT CHECK FAILED:", file=sys.stderr)
        for err in sorted(set(renderer.errors)):
            print(f"  - {err}", file=sys.stderr)
        return 1

    target_path = repo_root / HEADER_REL
    stats = renderer.summary_stats(content)

    if mode == "write":
        prev = target_path.read_text(encoding="utf-8") if target_path.exists() else None
        if prev != content:
            target_path.write_text(content, encoding="utf-8")
            print(f"updated {HEADER_REL} ({stats})")
        else:
            print(f"{HEADER_REL} already up to date ({stats})")
        return 0

    if not target_path.is_file():
        print(
            f"VERIKERNEL PUBLIC API CHECK FAILED: missing `{HEADER_REL}` "
            "(run `python3 verikernel/dsl/gen_dsl_api.py write`)",
            file=sys.stderr,
        )
        return 1

    existing = target_path.read_text(encoding="utf-8")
    if existing != content:
        diff = "".join(
            difflib.unified_diff(
                existing.splitlines(keepends=True),
                content.splitlines(keepends=True),
                fromfile=str(HEADER_REL),
                tofile=f"{HEADER_REL} (generated)",
            )
        )
        print(
            f"VERIKERNEL PUBLIC API CHECK FAILED: `{HEADER_REL}` is out of sync with "
            "implementation (run `python3 verikernel/dsl/gen_dsl_api.py write`):\n"
            f"{diff}",
            file=sys.stderr,
        )
        return 1

    print(f"verikernel PUBLIC_API.rs OK: {stats}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
