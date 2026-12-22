#!/usr/bin/env python3
"""Generate the trusted computing base and source counts in audit/tcb.md.

Classify Rust functions by mode, list the trusted declarations and count
the Python runtime, verification tools and deployment code separately.
Run python3 scripts/audit/tcb.py [--time | --check].
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit.check_kernel_sources import resolve_kernel_sources
from scripts.audit.rust_source import code_only


def integration_source_groups(inventory, scope_files):
    """Group integration sources by verification and deployment role."""
    qualification = {path for path in inventory
                     if path.startswith("kernels/backend/")
                     or path == "scripts/deployment/common.py"
                     or path == "scripts/prepare_deployment.py"
                     or (re.fullmatch(r"scripts/deployment/model_families/\w+\.py", path)
                         and not path.endswith('_scope.py'))}
    bridge = {
        "Makefile", "scripts/project.py", "python/vosti_kernels/kernel_interfaces.py",
        "python/vosti_kernels/runtime_bridge_scope.json", "audit/claim_surface.json",
        "scripts/audit/tcb.py", "scripts/audit/claim_ledger.py",
        "scripts/audit/check_verus_trust_manifest.py",
        *scope_files,
    } | {path for path in inventory if path.startswith("scripts/") and path not in qualification}
    return sorted(bridge), sorted(qualification)


def rust_module_name(path: Path) -> str:
    """Return a stable qualified module name for project Rust sources."""
    for source_root in (ROOT / "src", ROOT / "tests", ROOT / "examples"):
        try:
            relative = path.resolve().relative_to(source_root.resolve()).with_suffix("")
        except ValueError:
            continue
        parts = list(relative.parts)
        if parts and parts[-1] == "mod":
            parts.pop()
        return "::".join(parts) if parts else source_root.name
    return path.stem


def rust_source_files(directory: Path) -> list[Path]:
    """Return every Rust source below a crate/source subtree."""
    return sorted(directory.rglob("*.rs"))

_VISIBILITY = r"(?:pub(?:\s*\([^)]*\))?\s+)?"
FN_RE = re.compile(
    rf"^\s*{_VISIBILITY}(?:broadcast\s+)?(?:unsafe\s+)?(?:async\s+)?(?:const\s+)?"
    r"(?P<kind>(?:uninterp\s+spec|open\s+spec|closed\s+spec|spec|proof)\s+)?fn\s+"
    r"(?P<name>\w+)"
)
ATTR_EB = "#[verifier::external_body]"
ATTR_CFG_DISABLED = "#[cfg(any())]"
ATTR_CFG_HOST_ONLY = "#[cfg(not(verus_only))]"
TYPE_RE = re.compile(
    rf"^\s*{_VISIBILITY}(?:(?:tracked|ghost)\s+)?struct\s+(?P<name>\w+)"
)
IMPL_FOR_RE = re.compile(
    r"^\s*impl(?:\s*<[^>{}]*>)?\s+[^{}]+\s+for\s+(?P<owner>\w+)\s*\{"
)
IMPL_INHERENT_RE = re.compile(
    r"^\s*impl(?:\s*<[^>{}]*>)?\s+(?P<owner>\w+)\s*\{"
)
INLINE_MODULE_RE = re.compile(rf"^\s*{_VISIBILITY}mod\s+(?P<name>\w+)\s*\{{")


def classify(kind: str | None, eb: bool, host_only: bool = False) -> str:
    if kind is None:
        if host_only:
            return "exec-host"
        return "exec-trusted" if eb else "exec-verified"
    kind = kind.strip()
    if kind.startswith("uninterp"):
        return "uninterp"
    if kind.endswith("spec"):
        return "spec"
    if kind == "proof":
        return "proof-trusted" if eb else "proof"
    return "spec"


def _normalized_attribute(lines: list[str], start: int) -> tuple[str, int]:
    """Read one possibly multiline attribute and normalize insignificant spaces."""
    parts = []
    square_depth = 0
    index = start
    while index < len(lines):
        part = lines[index].strip()
        parts.append(part)
        square_depth += part.count("[") - part.count("]")
        index += 1
        if square_depth <= 0:
            break
    return re.sub(r"\s+", "", "".join(parts)), index


def _item_end(lines: list[str], start: int) -> tuple[int, int]:
    """Return the inclusive item end and non-comment LOC, or fail closed."""
    stack = []
    loc = 0
    index = start
    pairs = {")": "(", "]": "[", "}": "{"}
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        if stripped and not stripped.startswith("//"):
            loc += 1
        for column, char in enumerate(line):
            if char in "([{":
                stack.append(char)
            elif char in ")]}":
                if not stack or stack.pop() != pairs[char]:
                    raise ValueError(f"unbalanced declaration starting at line {start + 1}")
                if char == "}" and not stack:
                    # Verus signatures can contain quantified block expressions
                    # and struct literals before the function body. A signature
                    # expression continues into a clause, comma, operator, or
                    # the actual body; it must not truncate the source digest.
                    following = line[column + 1:].strip()
                    lookahead = index + 1
                    while not following and lookahead < len(lines):
                        following = lines[lookahead].strip()
                        lookahead += 1
                    continuation = re.match(
                        r"^(?:[,({)\[\].:+*/%<>=!&|^?\-]|"
                        r"(?:requires|ensures|recommends|decreases|returns|opens_invariants|"
                        r"no_unwind|when|via|where|else|as|is|has|matches)\b)", following)
                    if not continuation:
                        return index, loc
            elif char == ";" and not stack:
                return index, loc
        index += 1
    raise ValueError(f"unterminated declaration starting at line {start + 1}")


def _source_sha256(raw_lines: list[str], start: int, end: int) -> str:
    source = "".join(raw_lines[start : end + 1])
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def _impl_owners(lines: list[str]) -> dict[int, str]:
    """Map source lines inside an impl block to the impl target type."""
    owners = {}
    stack: list[tuple[int, str]] = []
    brace_depth = 0
    for line_number, line in enumerate(lines, 1):
        while stack and brace_depth < stack[-1][0]:
            stack.pop()
        if stack:
            owners[line_number] = stack[-1][1]
        code = line.split("//", 1)[0]
        match = IMPL_FOR_RE.match(code) or IMPL_INHERENT_RE.match(code)
        next_depth = brace_depth + code.count("{") - code.count("}")
        if match and "{" in code:
            stack.append((next_depth, match.group("owner")))
        brace_depth = next_depth
    return owners


def _module_owners(lines: list[str]) -> dict[int, tuple[str, ...]]:
    """Map lines to their enclosing inline modules (verus! is transparent)."""
    owners = {}
    stack = []
    depth = 0
    for line_number, code in enumerate(lines, 1):
        while stack and depth < stack[-1][0]:
            stack.pop()
        owners[line_number] = tuple(name for _, name in stack)
        match = INLINE_MODULE_RE.match(code)
        if match:
            stack.append((depth + 1, match["name"]))
        depth += code.count("{") - code.count("}")
        if depth < 0:
            raise ValueError(f"unbalanced Rust module scope at line {line_number}")
    if depth != 0:
        raise ValueError("unterminated Rust module scope")
    return owners


def _scan_rust_items(path: Path):
    items = []
    source = path.read_text(encoding="utf-8")
    raw_lines = source.splitlines(keepends=True)
    lines = code_only(source).splitlines()
    owners = _impl_owners(lines)
    modules = _module_owners(lines)
    pending_attributes: list[str] = []
    pending_start: int | None = None
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith("#["):
            if pending_start is None:
                pending_start = i
            attribute, i = _normalized_attribute(lines, i)
            if "external_body" in attribute and attribute != ATTR_EB:
                raise ValueError(
                    f"unsupported external_body attribute at {path}:{i}"
                )
            pending_attributes.append(attribute)
            continue
        m = FN_RE.match(line)
        if m and not stripped.startswith("//"):
            kind = (m.group("kind") or "").strip()
            if ATTR_EB in pending_attributes and kind.endswith("spec"):
                raise ValueError(
                    f"unsupported external_body spec function at {path}:{i + 1}"
                )
            host_only = ATTR_CFG_HOST_ONLY in pending_attributes
            if host_only and (kind or ATTR_EB in pending_attributes):
                raise ValueError(
                    f"unsupported host-only Verus/trusted function at {path}:{i + 1}"
                )
            cat = classify(
                m.group("kind"), ATTR_EB in pending_attributes, host_only
            )
            disabled = ATTR_CFG_DISABLED in pending_attributes
            source_start = pending_start if pending_start is not None else i
            j, loc = _item_end(lines, i)
            line_number = i + 1
            owner = owners.get(line_number)
            module = "::".join((rust_module_name(path), *modules[line_number]))
            identity = (
                f"{module}::{owner}::{m.group('name')}"
                if owner is not None
                else f"{module}::{m.group('name')}"
            )
            items.append(
                {
                    "name": m.group("name"),
                    "identity": identity,
                    "category": cat,
                    "loc": loc,
                    "line": line_number,
                    "end_line": j + 1,
                    "module": module,
                    "disabled": disabled,
                    "source_sha256": _source_sha256(raw_lines, source_start, j),
                }
            )
            pending_attributes = []
            pending_start = None
            i = j + 1
            continue
        type_match = TYPE_RE.match(line)
        if type_match and not stripped.startswith("//"):
            pending_attributes = []
            pending_start = None
            i += 1
            continue
        code = line.split("//", 1)[0]
        if re.search(r"\buninterp\b", code):
            raise ValueError(
                f"unrecognized uninterpreted declaration at {path}:{i + 1}"
            )
        if stripped and not stripped.startswith("//"):
            if ATTR_EB in pending_attributes:
                raise ValueError(
                    f"unrecognized external_body target at {path}:{i + 1}"
                )
            pending_attributes = []
            pending_start = None
        i += 1
    if ATTR_EB in pending_attributes:
        raise ValueError(f"unterminated external_body attribute in {path}")
    return items


def scan_rust(path: Path, *, include_disabled: bool = False):
    """Return active Rust/Verus functions as name/category/LOC/line tuples."""
    return [
        (item["name"], item["category"], item["loc"], item["line"])
        for item in _scan_rust_items(path)
        if include_disabled or not item["disabled"]
    ]


def scan_rust_item_records(path: Path, *, include_disabled: bool = False):
    """Qualified functions with source extents for checked-consumer auditing."""
    return [dict(item) for item in _scan_rust_items(path)
            if include_disabled or not item["disabled"]]


def scan_rust_trust(path: Path, *, include_disabled: bool = False):
    """Return qualified identities for soundness-critical trusted declarations."""
    return [
        (
            item["identity"],
            item["category"],
            item["loc"],
            item["line"],
        )
        for item in _scan_rust_items(path)
        if (include_disabled or not item["disabled"])
        and item["category"] in {"exec-trusted", "proof-trusted", "uninterp"}
    ]


def scan_rust_trust_records(path: Path, *, include_disabled: bool = False):
    """Return source-pinned records for trust-bearing function declarations."""
    return [
        dict(item)
        for item in _scan_rust_items(path)
        if (include_disabled or not item["disabled"])
        and item["category"] in {"exec-trusted", "proof-trusted", "uninterp"}
    ]


def scan_disabled_rust(path: Path):
    return [
        (item["identity"], item["category"], item["loc"], item["line"])
        for item in _scan_rust_items(path)
        if item["disabled"]
    ]


def scan_external_type_records(path: Path, *, include_disabled: bool = False):
    """Return source-pinned external-body structs omitted by fn accounting."""
    items = []
    source = path.read_text(encoding="utf-8")
    raw_lines = source.splitlines(keepends=True)
    lines = code_only(source).splitlines()
    modules = _module_owners(lines)
    pending_attributes: list[str] = []
    pending_start: int | None = None
    index = 0
    while index < len(lines):
        line = lines[index]
        line_number = index + 1
        stripped = line.strip()
        if stripped.startswith("#["):
            if pending_start is None:
                pending_start = index
            attribute, index = _normalized_attribute(lines, index)
            if "external_body" in attribute and attribute != ATTR_EB:
                raise ValueError(
                    f"unsupported external_body attribute at {path}:{index}"
                )
            pending_attributes.append(attribute)
            continue
        match = TYPE_RE.match(line)
        if match and ATTR_EB in pending_attributes:
            disabled = ATTR_CFG_DISABLED in pending_attributes
            source_start = pending_start if pending_start is not None else index
            end, _ = _item_end(lines, index)
            if include_disabled or not disabled:
                items.append(
                    {
                        "name": match.group("name"),
                        "identity": "::".join((rust_module_name(path), *modules[line_number], match.group("name"))),
                        "line": line_number,
                        "disabled": disabled,
                        "source_sha256": _source_sha256(
                            raw_lines, source_start, end
                        ),
                    }
                )
            pending_attributes = []
            pending_start = None
            index = end + 1
            continue
        if stripped and not stripped.startswith("//"):
            if ATTR_EB in pending_attributes and not FN_RE.match(line):
                raise ValueError(
                    f"unrecognized external_body target at {path}:{line_number}"
                )
            pending_attributes = []
            pending_start = None
        index += 1
    return items


def scan_external_types(path: Path):
    """Return external-body structs as name/line tuples."""
    return [
        (item["name"], item["line"])
        for item in scan_external_type_records(path)
    ]


def loc_of(path: Path) -> int:
    n = 0
    for l in path.read_text().splitlines():
        s = l.strip()
        if s and not s.startswith("#") and not s.startswith("//"):
            n += 1
    return n


def checked_output(args: list[str], cwd: Path) -> str:
    result = subprocess.run(args, cwd=cwd, capture_output=True, text=True)
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"command failed: {' '.join(args)}: {detail}")
    return result.stdout.strip()


def resolve_kernel_checkout() -> tuple[Path, str]:
    """Resolve the kernel directory and check its scoped source digests."""
    configured = os.environ.get("KERNELS_DIR")
    return resolve_kernel_sources(ROOT, Path(configured) if configured else None)


CATS = [
    "exec-verified",
    "exec-host",
    "exec-trusted",
    "proof",
    "proof-trusted",
    "spec",
    "uninterp",
]


def main() -> None:
    arguments = set(sys.argv[1:])
    if not arguments <= {"--time", "--check"}:
        raise SystemExit("usage: tcb.py [--time] [--check]")
    if "--time" in arguments and "--check" in arguments:
        raise SystemExit("--time and --check are mutually exclusive")
    do_time = "--time" in arguments
    check_only = "--check" in arguments
    out = []
    out.append("# Trusted computing base and proof inventory\n")
    out.append(
        "The trusted computing base (TCB) includes code and assumptions on which "
        "the [proof](../docs/verification.md) relies. The [claim ledger](claims.md) "
        "connects each property to its source and lists imported certificates.\n"
    )
    out.append(
        "Generate this inventory with `python3 scripts/audit/tcb.py`. "
        "Use `python3 scripts/audit/tcb.py --check` to check freshness. "
        "The [setup guide](../docs/setup.md#cpu-side-checks) covers verification and tests. "
        "The [deployment guide](../docs/deployment.md) covers qualification on a GPU.\n"
    )
    out.append("## Reading the counts\n")
    out.append(
        "- Verus checks executable and proof bodies against their specifications under the stated assumptions."
    )
    out.append(
        "- Host-only functions compile under `#[cfg(not(verus_only))]` and are absent from "
        "the Verus intermediate representation (VIR). Verus assumes the postconditions "
        "of `external_body` functions. Both groups belong to the TCB."
    )
    out.append(
        "- Trusted proof functions supply axioms. Uninterpreted functions stand for operations "
        "whose meanings the model leaves abstract. The table counts ordinary specification definitions separately."
    )
    out.append(
        "- The Python runtime, kernel verifier, proof drivers and deployment tools run outside Verus. "
        "Backend probes and bounded diagnostics supply evidence for the cases they exercise.\n"
    )

    per_module: dict[str, dict[str, int]] = {}
    inventories: dict[str, list[tuple[str, str, str, int]]] = {
        "exec-host": [],
        "exec-trusted": [],
        "proof-trusted": [],
        "uninterp": [],
    }
    external_types: list[tuple[str, str, str, int]] = []
    disabled_items: list[tuple[str, str, int, int]] = []
    for f in rust_source_files(ROOT / "src"):
        module = rust_module_name(f)
        source_path = f.relative_to(ROOT).as_posix()
        items = scan_rust(f)
        disabled_items.extend(
            (identity, category, loc, line)
            for identity, category, loc, line in scan_disabled_rust(f)
        )
        external_types.extend(
            (module, source_path, name, line)
            for name, line in scan_external_types(f)
        )
        agg = {c: 0 for c in CATS}
        cnt = {c: 0 for c in CATS}
        for name, cat, loc, line in items:
            agg[cat] += loc
            cnt[cat] += 1
            if cat in inventories:
                inventories[cat].append((module, source_path, name, line))
        if any(cnt.values()):
            per_module[module] = {
                "loc": {c: agg[c] for c in CATS},
                "cnt": {c: cnt[c] for c in CATS},
            }

    out.append("## Rust and Verus by module\n")
    out.append(
        "The last column counts declarations. The other numeric columns count lines "
        "inside functions, excluding blank lines and lines containing only comments.\n"
    )
    out.append("| Module | Verified code | Host only | Trusted code | Proof | Trusted proof | Specification | Uninterpreted declarations |")
    out.append("|---|---|---|---|---|---|---|---|")
    tot = {c: 0 for c in CATS}
    totc = {c: 0 for c in CATS}
    for mod, d in per_module.items():
        for c in CATS:
            tot[c] += d["loc"][c]
            totc[c] += d["cnt"][c]
        out.append(
            f"| {mod} | {d['loc']['exec-verified']} | {d['loc']['exec-host']} "
            f"| {d['loc']['exec-trusted']} "
            f"| {d['loc']['proof']} | {d['loc']['proof-trusted']} | {d['loc']['spec']} "
            f"| {d['cnt']['uninterp']} |")
    out.append(
        f"| **total** | **{tot['exec-verified']}** | **{tot['exec-host']}** "
        f"| **{tot['exec-trusted']}** "
        f"| **{tot['proof']}** | **{tot['proof-trusted']}** | **{tot['spec']}** "
        f"| **{totc['uninterp']}** |")
    out.append("")
    out.append("### Functions and opaque types\n")
    out.append("| Kind | Count |")
    out.append("| --- | ---: |")
    out.append(f"| Verified executable functions | {totc['exec-verified']} |")
    out.append(f"| Host-only functions | {totc['exec-host']} |")
    out.append(f"| Trusted executable functions | {totc['exec-trusted']} |")
    out.append(f"| Checked proof functions | {totc['proof']} |")
    out.append(f"| Trusted proof functions | {totc['proof-trusted']} |")
    out.append(f"| Specification functions | {totc['spec']} |")
    out.append(f"| Uninterpreted functions | {totc['uninterp']} |")
    out.append(f"| Opaque executable and tracked types | {len(external_types)} |\n")
    out.append(
        "`make verify-engine` compares the active trusted declarations in the source "
        "with the function and data type records in the VIR emitted by Verus.\n"
    )
    disabled_counts: dict[str, int] = {}
    disabled_loc: dict[str, int] = {}
    for _, category, loc, _ in disabled_items:
        disabled_counts[category] = disabled_counts.get(category, 0) + 1
        disabled_loc[category] = disabled_loc.get(category, 0) + loc
    if disabled_items:
        detail = ", ".join(
            f"{disabled_counts[category]} {category} functions / "
            f"{disabled_loc[category]} LOC"
            for category in sorted(disabled_counts)
        )
        out.append(
            f"Active totals exclude items disabled by `cfg` ({detail}).\n"
        )

    nonproduction = []
    for scope, directory in (
        ("example", ROOT / "examples"),
        ("test", ROOT / "tests"),
    ):
        for path in rust_source_files(directory):
            for record in scan_rust_trust_records(path):
                nonproduction.append(
                    (
                        scope,
                        record["identity"],
                        record["category"],
                        record["source_sha256"],
                    )
                )
            for record in scan_external_type_records(path):
                nonproduction.append(
                    (
                        scope,
                        record["identity"],
                        "external-type",
                        record["source_sha256"],
                    )
                )
    out.append("## Trusted declarations outside production\n")
    if nonproduction:
        out.append(
            "`audit/claim_surface.json` records the source digest of each declaration "
            "outside the production theorem.\n"
        )
        out.append("| scope | declaration | category | source SHA-256 |")
        out.append("|---|---|---|---|")
        for scope, identity, category, source_digest in nonproduction:
            out.append(
                f"| {scope} | `{identity}` | {category} | `{source_digest}` |"
            )
        out.append("")
    else:
        out.append("No trusted declarations appear in `tests/` or `examples/`.\n")

    out.append("## Trusted Python runtime\n")
    py_total = 0
    out.append("| File | Lines of code |")
    out.append("|---|---|")
    python_runtime_root = ROOT / "python" / "vosti_kernels"
    for f in sorted(
        path
        for path in python_runtime_root.rglob("*.py")
        if "__pycache__" not in path.parts
    ):
        n = loc_of(f)
        py_total += n
        out.append(f"| {f.relative_to(ROOT).as_posix()} | {n} |")
    out.append(f"| **total** | **{py_total}** |\n")

    out.append("## Kernels and verification tools\n")
    mk, kernel_sources = resolve_kernel_checkout()
    tk = sum(loc_of(f) for f in (mk / "triton_kernels").glob("*.py"))
    ir = sum(loc_of(f) for f in (mk / "ir").glob("*.py") if not f.name.startswith("test_"))
    diagnostics = sum(loc_of(f) for f in (mk / "diagnostics").glob("*.py"))
    ir_test = sum(loc_of(f) for f in (mk / "tests").rglob("*.py"))
    out.append(
        f"The digest of the kernel and support sources is `{kernel_sources}`. "
        "The audit checks these files against every family's `scope.json`.\n"
    )
    out.append("| Component | Lines of code |")
    out.append("| --- | ---: |")
    out.append(f"| Triton kernels and wrappers | {tk} |")
    out.append(f"| Trusted verifier, including translation, region analysis and Z3 encoding | {ir} |")
    out.append(f"| Independent checks for logical write conflicts and bounded suffix independence | {diagnostics} |")
    out.append(f"| Verifier tests | {ir_test} |\n")

    out.append("## Proof drivers and interface checks\n")
    # Share the tracked, static-import inventory with effort accounting.
    # New model helpers and binding modules must not need another manual list.
    from scripts.effort.account import source_inventory, script_dependencies, tracked
    inventory, scope_files = source_inventory(ROOT)
    audit_dependencies = script_dependencies(ROOT, tracked(ROOT), [
        "scripts/audit/claim_ledger.py", "scripts/audit/check_verus_trust_manifest.py",
        *(str(path.relative_to(ROOT)) for path in (ROOT / "scripts/verification/diagnostics").glob("verify_*_kernel_races.py")),
    ])
    bridge_paths, qualification_paths = integration_source_groups(
        set(inventory) | audit_dependencies, scope_files)
    bridge_files = [(path, ROOT / path) for path in bridge_paths]
    bridge_total = 0
    out.append("| File | Lines of code |")
    out.append("|---|---|")
    for label, path in bridge_files:
        n = loc_of(path)
        bridge_total += n
        out.append(f"| {label} | {n} |")
    out.append(f"| **total** | **{bridge_total}** |\n")
    out.append(
        "These trusted tools define the claims, select proof cases and interpret results. "
        "The line count excludes generated records such as `audit/attention_kernel_interfaces.json`. "
        "Kernel verification compares those records with fresh results.\n"
    )

    out.append("## Deployment tools\n")
    qualification_files = [(path, ROOT / path) for path in qualification_paths]
    qualification_total = 0
    out.append("| File | Lines of code |")
    out.append("|---|---|")
    for label, path in qualification_files:
        n = loc_of(path)
        qualification_total += n
        out.append(f"| {label} | {n} |")
    out.append(f"| **total** | **{qualification_total}** |\n")
    out.append(
        "These tools select cases, run verification and probe the backend before sealing "
        "a bundle. They are trusted because an error could admit a deployment with insufficient "
        "evidence. The verifier count includes the requirement exporter in `kernels/ir`.\n"
    )

    out.append("## Trusted declarations by source location\n")
    out.append("### Host-only functions\n")
    for mod, source_path, name, line in inventories["exec-host"]:
        out.append(f"- `{mod}::{name}` (`{source_path}:{line}`)")
    out.append("")
    out.append("### Opaque executable and tracked types\n")
    for mod, source_path, name, line in external_types:
        out.append(f"- `{mod}::{name}` (`{source_path}:{line}`)")
    out.append("")
    out.append("### Uninterpreted functions\n")
    for mod, source_path, name, line in inventories["uninterp"]:
        out.append(f"- `{mod}::{name}` (`{source_path}:{line}`)")
    out.append("\n### Trusted proof functions\n")
    for mod, source_path, name, line in inventories["proof-trusted"]:
        out.append(f"- `{mod}::{name}` (`{source_path}:{line}`)")
    out.append("\n### Trusted executable functions (`external_body`)\n")
    for mod, source_path, name, line in inventories["exec-trusted"]:
        out.append(f"- `{mod}::{name}` (`{source_path}:{line}`)")
    out.append("")

    if do_time:
        out.append("## Verification time including setup\n")
        t0 = time.time()
        r = subprocess.run(["make", "verify-engine"], cwd=ROOT, capture_output=True, text=True)
        dt = time.time() - t0
        res = [l for l in (r.stdout + r.stderr).splitlines() if "verification results" in l]
        status = "PASS" if r.returncode == 0 else f"FAIL (exit {r.returncode})"
        out.append(f"- `make verify-engine` {status} in {dt:.0f} s. "
                   f"{res[-1].split('::')[-1].strip() if res else 'n/a'}")
        t0 = time.time()
        r = subprocess.run(["make", "verify-kernels"], cwd=ROOT, capture_output=True, text=True)
        dt = time.time() - t0
        status = "PASS" if r.returncode == 0 else f"FAIL (exit {r.returncode})"
        out.append(f"- `make verify-kernels` {status} in {dt:.0f} s")
        out.append("")

    rendered = "\n".join(out).rstrip() + "\n"
    destination = ROOT / "audit" / "tcb.md"
    if check_only:
        if not destination.is_file() or destination.read_text() != rendered:
            raise SystemExit(
                "Run python3 scripts/audit/tcb.py to refresh the stale audit/tcb.md"
            )
        print("audit/tcb.md is fresh")
    else:
        destination.write_text(rendered)
        print(f"wrote audit/tcb.md ({len(out)} lines)")


if __name__ == "__main__":
    main()
