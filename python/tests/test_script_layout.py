"""Command-line tools resolve their checkout without shell-specific Python paths."""

import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("script", (
    "checks/engine.py", "checks/reference.py", "checks/reference_suite.py",
    "checks/kv_store_effect.py", "effort/account.py",
    "common/gpu_monitor.py", "serving_benchmark/workloads/sharegpt.py",
    "verification/verify_kernel_contracts.py",
    "verification/verify_attention_interfaces.py",
    "verification/verify_rectangular_interfaces.py",
    "verification/verify_mutation_interfaces.py",
))
def test_help_outside_checkout_without_pythonpath(script, tmp_path):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script), "--help"],
        cwd=tmp_path, env=env, capture_output=True, text=True, check=True,
    )
    assert "usage:" in result.stdout
