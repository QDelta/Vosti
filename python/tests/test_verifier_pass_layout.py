"""Keep the shared kernel verifier separate from optional diagnostics."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(), filename=str(path))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
        elif isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
    return imported


class VerifierPassLayoutTests(unittest.TestCase):
    def test_structural_driver_does_not_import_optional_passes(self) -> None:
        imports = _imported_modules(
            ROOT / "scripts/verification" / "verify_kernel_contracts.py"
        )
        self.assertNotIn("diagnostics.race", imports)
        self.assertNotIn("diagnostics.suffix_independence", imports)
