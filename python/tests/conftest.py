"""Only the specification tests need the compiler-resolved dependency graph."""

from pathlib import Path

import pytest


def pytest_addoption(parser):
    parser.addoption("--engine-vir", type=Path, help="Reuse the whole-crate VIR from this proof run")


@pytest.fixture(scope="session")
def compiler_closure(pytestconfig):
    from scripts.effort.dependencies import ROOT, compile_declarations, extract

    vir = pytestconfig.getoption("--engine-vir")
    declarations = compile_declarations() if vir is None else extract(vir, ROOT)

    def closure(root):
        pending = ["vosti_verus::" + root]
        seen = {}
        while pending:
            name = pending.pop()
            if name not in seen:
                seen[name] = declarations[name]
                pending.extend(seen[name]["references"])
        return seen

    return closure
