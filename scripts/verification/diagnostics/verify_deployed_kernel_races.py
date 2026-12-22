#!/usr/bin/env python3
"""Check logical cross-program write disjointness for all deployed kernel cases.

This pass is deliberately separate from regional, causal, and relational
acceptance.  It proves a per-logical-tensor property only.  Physical layout,
cross-parameter no-alias, address arithmetic, and launch correspondence remain
explicit obligations and are never synthesized from opaque allocation names.

Run through the shared project environment:

    uv run --locked python scripts/verification/diagnostics/verify_deployed_kernel_races.py
"""

from __future__ import annotations

import importlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
for path in (ROOT, ROOT / "python", ROOT / "kernels"):
    sys.path.insert(0, str(path))

from diagnostics.race import prove_logical_write_disjointness_from_annotations  # noqa: E402

from scripts.verification.engine_kernel_bindings import required_kernel_goal_bindings  # noqa: E402
from scripts.verification.kernel_interface_registry import load_registry  # noqa: E402
from scripts.verification.kernel_qualification_inventory import selected_kernel_cases  # noqa: E402


def main() -> None:
    # All cases use the same store analysis. Dense catalogs additionally
    # declare required outputs, checked against each family's annotations.
    qualification, _ = load_registry()
    catalogs = {}
    for family, entry in qualification.items():
        if entry["inventory"] == "contract_catalog":
            policy = importlib.import_module(f"scripts.deployment.model_families.{family}_scope").SCOPE
            policy.validate_contract_catalog()
            catalogs[family] = policy
    cases = selected_kernel_cases()
    all_ok = True
    checked_surfaces = set()
    for contract, constants, families in cases:
        source_file, kernel_name = contract["source"], contract["kernel"]
        source = (ROOT / "kernels/triton_kernels" / source_file).read_text()
        label = ", ".join(f"{key}={value}" for key, value in constants.items())
        try:
            for family in sorted(families & catalogs.keys()):
                key = (family, source_file, kernel_name)
                if key not in checked_surfaces:
                    catalogs[family].validate_post_surface(source_file, kernel_name, source)
                    checked_surfaces.add(key)
            result = prove_logical_write_disjointness_from_annotations(
                source,
                kernel_name,
                constants,
                goal_name=required_kernel_goal_bindings(contract)["batch"],
                timeout_ms=5000,
            )
        except Exception as error:
            all_ok = False
            print(f"[FAILED] {kernel_name}({label})")
            print(f"         raised {type(error).__name__}: {error}")
            continue

        if result.ok:
            print(f"[LOGICAL WRITE-DISJOINTNESS PASS] {kernel_name}({label})")
        else:
            all_ok = False
            print(f"[FAILED] {kernel_name}({label})")
            for check in result.checks:
                if not check.proved:
                    print(f"         logical-write-race:{check.name}: {check.details}")

    if not all_ok:
        print("Some deployed logical write-disjointness cases FAILED.")
        raise SystemExit(1)

    kernels = {(c["source"], c["kernel"]) for c, _, _ in cases}
    print(
        f"All {len(cases)} deployed logical write-disjointness cases passed for "
        f"{len(kernels)} engine-reachable kernels."
    )
    print("NOT DISCHARGED by this pass:")
    print("  - injective logical-to-physical writable layouts")
    print("  - physical no-alias between distinct writable tensor parameters")
    print("  - address-arithmetic and memory-safety obligations")
    print("  - correspondence between analyzed and executed launch arguments")


if __name__ == "__main__":
    main()
