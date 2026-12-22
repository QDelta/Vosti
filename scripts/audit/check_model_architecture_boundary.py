#!/usr/bin/env python3
"""Check the family registry, dispatch boundaries and certificate inventory.

Rust and Verus resolve the actual signatures. Python tests exercise the
loaders, runtime and deployment APIs with the installed family modules.
"""

from __future__ import annotations

import ast
from importlib.util import resolve_name
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.verification.kernel_interface_registry import OWNERSHIP, validate_registry
from scripts.audit.rust_source import code_only


# These files are the closed semantic/proof dispatch surface. A new payload
# variant may be mentioned here, but not in scheduler or unrelated proof code.
PAYLOAD_VARIANT_FILES = {
    "src/boundary/tensor_runtime.rs",
    "src/proof/model/types.rs",
    "src/proof/engine/architecture.rs",
    "src/proof/model/architecture.rs",
    "src/proof/model/relocation.rs",
    "src/exec/dense_swiglu_model.rs",
}

# Physical weights/runtime variants are confined to family construction and
# execution adapters. The Engine itself consumes only their common facade.
EXEC_VARIANT_FILES = {
    "src/boundary/model_deployment.rs",
    "src/boundary/tensor_runtime.rs",
    "src/exec/model.rs",
}

PAYLOAD_VARIANT = re.compile(r"\bModelWeightsArchitectureRepr::[A-Za-z0-9_]+")
EXEC_VARIANT = re.compile(r"\b(?:RT::)?Model(?:Weights|Runtime)::[A-Za-z0-9_]+")
ENGINE_ARCHITECTURE = re.compile(r"\bModelArchitecture::(?P<variant>[A-Za-z0-9_]+)")
ENGINE_RUNTIME = re.compile(r"\b(?:RT::)?ModelRuntime::(?P<variant>[A-Za-z0-9_]+)")

GENERIC_PROOF_DISPATCH_FILES = {
    "src/exec/model.rs",
    "src/proof/engine/architecture.rs",
    "src/proof/model/architecture.rs",
    "src/proof/model/relocation.rs",
}

# The neutral physical facade and its checked deployment assembler are the
# reviewed locations allowed to inspect the closed family-owned weight/runtime
# sums. No scheduler, Engine, or unrelated boundary module receives this
# exception.
GENERIC_PHYSICAL_DISPATCH_FILES = {
    "src/boundary/model_deployment.rs",
    "src/boundary/tensor_runtime.rs",
}

# These existing closed configuration projections need the family-owned data,
# but may not import a family's executable helpers or weight/deployment code.
CONFIGURATION_DATA_IMPORT_FILES = {
    "src/proof/model/types.rs",
    "src/boundary/dense_layer_primitives.rs",
}

# Common dispatch for CUDA graph adapters.
GRAPH_DISPATCH_FILES = {
    "src/exec/model_families/mod.rs",
}

COMMON_DEPLOYMENT_OPERATIONS = (
    "checkpoint_contents_valid",
    "staged_kernel_plan",
    "backend_qualified_kernel_plan",
    "assemble_qualified_model",
)

CRATE_IMPORT = re.compile(r"\buse\s+crate::(?P<path>[^;]+);")
PHYSICAL_WEIGHT_DECLARATION = re.compile(
    r"\bpub\s+(?:tracked\s+)?struct\s+"
    r"(?P<name>[A-Za-z_][A-Za-z0-9_]*(?:Layer|Model)Weights(?:Perms)?)\b"
)


def _is_configuration_data_import(path: str, families: set[str]) -> bool:
    match = re.fullmatch(
        r"boundary::model_families::(\w+)::config::(\w+|\{[^{}]+\})", path
    )
    if match is None or match[1] not in families:
        return False
    names = [name.strip() for name in match[2].strip("{}").split(",") if name.strip()]
    return bool(names) and all(re.fullmatch(
        r"[A-Z][A-Za-z0-9]*Config|[A-Z][A-Z0-9_]*", name
    ) for name in names)


def _is_family_adapter_import(imported_path: str) -> bool:
    """Whether an import names only the reviewed family adapter surface."""

    compact = " ".join(imported_path.split())
    family_root = r"(?:(?:boundary|exec)::)?model_families"
    if re.fullmatch(
        rf"{family_root}\s+as\s+[A-Za-z_][A-Za-z0-9_]*", compact
    ):
        return True
    if re.fullmatch(rf"{family_root}::\{{.*\}}", compact):
        return True
    return bool(
        re.fullmatch(
            rf"{family_root}::[A-Za-z_][A-Za-z0-9_]*"
            r"\s+as\s+[A-Za-z_][A-Za-z0-9_]*",
            compact,
        )
    )


def _matches(path: str, text: str, pattern: re.Pattern[str]) -> list[str]:
    return [
        f"{path}:{line_number}: {match.group(0)}"
        for line_number, line in enumerate(text.splitlines(), start=1)
        for match in pattern.finditer(line)
    ]


FAMILY_MODULE = re.compile(r"^\s*pub(?:\([^)]*\))?\s+mod\s+(\w+)\s*;", re.MULTILINE)


def _rust(path: Path) -> str:
    return code_only(path.read_text())


def _modules(root: Path, relative: str, expected: set[str], errors: list[str]):
    directory = root / relative
    module = directory / "mod.rs"
    if not module.is_file():
        errors.append(f"missing adapter module: {relative}/mod.rs")
        return
    declared = FAMILY_MODULE.findall(_rust(module))
    if sorted(declared) != sorted(expected):
        errors.append(f"adapter set differs at {relative}: expected={sorted(expected)}, declared={declared}")
    for name in expected:
        if not ((directory / name / "mod.rs").is_file() or (directory / f"{name}.rs").is_file()):
            errors.append(f"missing adapter module: {relative}/{name}")


def _check_adapters(root, families, compositions, errors):
    for layer in ("boundary", "exec"):
        _modules(root, f"src/{layer}/model_families", families, errors)
    _modules(root, "src/proof/model/families", set(compositions.values()), errors)

    for family in families:
        path = root / f"src/boundary/model_families/{family}/deployment.rs"
        text = _rust(path)
        aliases = re.findall(r"\buse\s+crate::boundary::model_deployment\s+as\s+(\w+)\s*;", text)
        for operation in COMMON_DEPLOYMENT_OPERATIONS:
            if not any(re.search(rf"\b{alias}::{operation}\s*\(", text) for alias in aliases):
                errors.append(f"family deployment bypasses common assembly: {family}: {operation}")


def _check_runtime(root, families, errors):
    runtime_root = root / "python/vosti_kernels"
    directory = runtime_root / "model_families"
    # Static imports may use a family's own helpers, but not another adapter's
    # internals. The common runtime selects adapters through its closed registry.
    for path in runtime_root.rglob("*.py"):
        relative = path.relative_to(runtime_root)
        owner = relative.parts[1] if relative.parts[0] == "model_families" and len(relative.parts) > 2 else None
        package = ".".join(("vosti_kernels", *relative.parts[:-1]))
        for node in ast.walk(ast.parse(path.read_text())):
            imports = []
            if isinstance(node, ast.Import):
                imports = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                module = "." * node.level + (node.module or "")
                module = resolve_name(module, package) if node.level else module
                imports = [module, *(module + "." + alias.name for alias in node.names)]
            for module in imports:
                parts = module.split(".")
                if (parts[:2] == ["vosti_kernels", "model_families"]
                        and len(parts) > 2 and parts[2] in families
                        and parts[2] != owner):
                    errors.append(f"runtime source imports another family: {relative}: {module}")
    installed = {scope.parent.name for scope in directory.glob("*/scope.json")}
    if installed != families:
        errors.append(f"runtime family scopes differ: {sorted(installed)}")


def _check_certificates(root, interfaces, errors):
    directory = root / "src/boundary/backend_certificates"
    expected = {entry["generated"] for entry in interfaces.values()}
    expected |= {"src/boundary/backend_certificates/mod.rs",
                 "src/boundary/backend_certificates/support.rs"}
    actual = {path.relative_to(root).as_posix() for path in directory.rglob("*.rs")}
    if actual != expected:
        errors.append("backend certificate inventory is not closed")
    module = directory / "mod.rs"
    if module.is_file():
        declared = FAMILY_MODULE.findall(_rust(module))
        expected_modules = {"support"} | {Path(e["generated"]).stem for e in interfaces.values()}
        if len(declared) != len(set(declared)) or set(declared) != expected_modules:
            errors.append("backend certificate module declarations differ from inventory")
    support = directory / "support.rs"
    if support.is_file():
        source = support.read_text()
        if "@kernel-import-begin" in source or "external_body" in _rust(support):
            errors.append("backend certificate support must not import a trusted theorem")
    for entry in interfaces.values():
        for relative in (entry["manifest"], entry["generator"],
                         *(m["path"] for m in entry["consumer_modules"])):
            if not (root / relative).is_file():
                errors.append(f"missing shared kernel interface artifact: {relative}")


def _check_source_boundaries(root, families, errors):
    family_names = {name.replace("_", "") for name in families}
    for source in sorted((root / "src").rglob("*.rs")):
        relative = source.relative_to(root).as_posix()
        text = _rust(source)
        parts = source.relative_to(root / "src").parts
        owner = (parts[2] if len(parts) > 3 and parts[0] in {"boundary", "exec"}
                 and parts[1] == "model_families" and parts[2] in families else None)
        composition = relative.startswith("src/proof/model/families/")
        if owner is None:
            for declaration in PHYSICAL_WEIGHT_DECLARATION.findall(text):
                if any(name in declaration.lower().replace("_", "") for name in family_names):
                    errors.append(f"family physical weight declaration outside owned boundary: "
                                  f"{relative}: {declaration}")
        for match in CRATE_IMPORT.finditer(text):
            imported = match.group("path")
            named = {family for family in families if family in imported.lower()}
            if owner and named - {owner}:
                errors.append(f"model family imports another family implementation: {relative}: {imported}")
            if not owner and named:
                if relative in CONFIGURATION_DATA_IMPORT_FILES and _is_configuration_data_import(imported, families):
                    continue
                if relative in GENERIC_PHYSICAL_DISPATCH_FILES | GRAPH_DISPATCH_FILES:
                    continue
                if relative in GENERIC_PROOF_DISPATCH_FILES and _is_family_adapter_import(imported):
                    continue
                errors.append(f"family-neutral source imports a family implementation: {relative}: {imported}")
        if not owner and not composition and relative not in (
                PAYLOAD_VARIANT_FILES | GRAPH_DISPATCH_FILES):
            errors.extend(f"architecture payload dispatch outside closed boundary: {item}"
                          for item in _matches(relative, text, PAYLOAD_VARIANT))
        if not owner and relative not in EXEC_VARIANT_FILES | GRAPH_DISPATCH_FILES:
            errors.extend(f"physical model dispatch outside executable boundary: {item}"
                          for item in _matches(relative, text, EXEC_VARIANT))
        if relative == "src/exec/engine.rs":
            for pattern in (ENGINE_ARCHITECTURE, ENGINE_RUNTIME):
                errors.extend(f"generic Engine contains a concrete family case: {item}"
                              for item in _matches(relative, text, pattern))


def architecture_boundary_errors(root: Path = ROOT) -> list[str]:
    """Audit the family boundaries without importing model implementations."""
    errors = []
    try:
        manifest = json.loads((root / OWNERSHIP).read_text())
        qualification, interfaces = validate_registry(manifest, root)
        families = set(manifest["families"])
        compositions = manifest.get("family_compositions")
        if (not isinstance(compositions, dict) or set(compositions) != families
                or not all(isinstance(v, str) and re.fullmatch(r"[a-z][a-z0-9_]*", v)
                           for v in compositions.values())):
            return ["family_compositions must map every family to a proof composition"]
        _check_adapters(root, families, compositions, errors)
        _check_runtime(root, set(qualification), errors)
        _check_certificates(root, interfaces, errors)
        _check_source_boundaries(root, families, errors)
    except (OSError, ValueError, SyntaxError, KeyError, TypeError, ImportError) as error:
        errors.append(f"invalid architecture inventory: {error}")
    return errors


def main() -> int:
    errors = architecture_boundary_errors()
    if errors:
        print("model architecture boundary check failed:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1
    print("Model architecture PASS: family scopes, shared certificates and closed dispatch")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
