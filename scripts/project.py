#!/usr/bin/env python3
"""Run Vosti proofs, tests and diagnostics from the repository root."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import sysconfig

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class Gates:
    def __init__(self):
        self.env = os.environ.copy()
        self.verus = self.env.get("VERUS", str(Path.home() / ".local/verus/verus"))
        self.cargo_verus = self.env.get("CARGO_VERUS", str(Path.home() / ".local/verus/cargo-verus"))
        self.env["VERUS"] = self.verus
        self.env.setdefault("PYO3_PYTHON", sys.executable)
        self.env["PYTHONPATH"] = os.pathsep.join(map(str, (
            ROOT, ROOT / "python", ROOT / "kernels", ROOT / "scripts",
        ))) + os.pathsep + self.env.get("PYTHONPATH", "")
        self.env["LD_LIBRARY_PATH"] = str(sysconfig.get_config_var("LIBDIR") or "") + os.pathsep + self.env.get("LD_LIBRARY_PATH", "")
        executable = shutil.which(self.verus)
        if executable:
            self.env["PATH"] = str(Path(executable).absolute().parent) + os.pathsep + self.env.get("PATH", "")
        self.env["VOSTI_FRAMEWORK_ROOT"] = str(ROOT)
        self.env["VOSTI_KERNEL_ROOT"] = self.env.get("KERNELS_DIR") or str(ROOT / "kernels")
        self.target = Path(self.env.get("VERUS_CLAIM_TARGET_DIR") or ROOT / "target/verus-claim").absolute()
        self.vir_dir = Path(self.env.get("VERUS_CLAIM_VIR_LOG_DIR") or self.target / "trust-vir").absolute()

    def run(self, *args, cwd=ROOT):
        command = list(map(str, args))
        print(f"+ {shlex.join(command)}", flush=True)
        subprocess.run(command, cwd=cwd, env=self.env, check=True)

    def python(self, script, *args, cwd=ROOT):
        self.run(sys.executable, ROOT / script, *args, cwd=cwd)

    def require_verus(self):
        if not shutil.which(self.verus):
            raise ValueError(f"Could not find {self.verus!r}. Set VERUS to the Verus executable.")

    def architecture(self):
        self.python("scripts/audit/check_model_architecture_boundary.py")

    def kernel_sources(self):
        self.python("scripts/audit/check_kernel_sources.py", "--kernel-root", self.env["VOSTI_KERNEL_ROOT"])

    def verify_engine(self):
        self.require_verus()
        if self.target.resolve() in {ROOT, Path.home(), Path("/")}:
            raise ValueError("VERUS_CLAIM_TARGET_DIR must be a dedicated build directory")
        self.vir_dir.mkdir(parents=True, exist_ok=True)
        self.target.mkdir(parents=True, exist_ok=True)
        # Mark the build directory as disposable for backup tools.
        (self.target / "CACHEDIR.TAG").write_text(
            "Signature: 8a477f597d28d172789f06886806bc55\n"
            "# Disposable Cargo build cache; https://bford.info/cachedir/\n"
        )
        # Cargo can miss changes to forwarded Verus flags. Rebuild this
        # package so a focused run cannot leave us with a partial VIR.
        self.run("cargo", "clean", "-p", "vosti-verus", "--target-dir", self.target)
        vir = self.vir_dir / "crate-simple.vir"
        vir.unlink(missing_ok=True)
        self.run(self.cargo_verus, "verify", "--fwd-verus-args-to", "roots",
                 "--target-dir", self.target, "--", "--log", "vir-simple",
                 "--log-dir", self.vir_dir)
        if not vir.is_file() or not vir.stat().st_size:
            raise ValueError("Verus did not emit a fresh, nonempty crate-simple.vir")
        self.python("scripts/audit/check_verus_trust_manifest.py", vir)
        return vir

    def examples(self):
        self.require_verus()
        self.run(self.cargo_verus, "verify", "--target-dir", self.target, "--examples")

    def verify_kernels(self):
        self.kernel_sources()
        self.python("scripts/verification/verify_kernel_contracts.py")

    def verify(self):
        vir = self.verify_engine()
        self.verify_kernels()
        return vir

    def test(self, suite="all", *, verified_vir=None):
        # All local tests run without a GPU, including on CUDA hosts.
        self.env["CUDA_VISIBLE_DEVICES"] = ""
        if suite in {"all", "python", "kernels"}:
            self.require_verus()
        if suite in {"all", "rust"}:
            self.run("cargo", "test", "--locked", "--features", "openai-server",
                     "--lib", "--tests")
        if suite == "all":
            self.run("cargo", "build", "--locked", "--features", "openai-server", "--examples")
        if suite in {"all", "python"}:
            # The full check already has a fresh typed graph from the engine proof.
            graph = ("--engine-vir", verified_vir) if verified_vir else ()
            self.run(sys.executable, "-m", "pytest", "-q", "python/tests", *graph)
        if suite == "runtime":
            tests = ROOT / "python/tests"
            self.run(sys.executable, "-m", "pytest", "-q",
                     *sorted(tests.glob("test_*_runtime.py")), *sorted(tests.glob("test_*_loader.py")),
                     tests / "test_model_profile.py", tests / "test_kernel_selection.py",
                     tests / "test_dense_launch_plan.py", tests / "test_attention_verified_only.py")
            self.run(sys.executable, "-m", "pytest", "-q", "tests/runtime", cwd=ROOT / "kernels")
        if suite in {"all", "kernels"}:
            self.run(sys.executable, "-m", "pytest", "-q", "tests", cwd=ROOT / "kernels")
        if suite == "checkpoint":
            self.run(sys.executable, "-m", "unittest", "discover", "-s",
                     "python/integration", "-p", "test_*.py", "-v")

    def diagnostics(self):
        self.python("scripts/verification/diagnostics/verify_deployed_kernel_races.py", cwd=ROOT / "kernels")
        self.python("kernels/scripts/verify_suffix_independence.py", cwd=ROOT / "kernels")

    def check(self):
        vir = self.verify()
        self.python("scripts/audit/claim_ledger.py")
        self.examples()
        self.test(verified_vir=vir)
        self.diagnostics()

    def generate(self):
        self.kernel_sources()
        self.python("scripts/verification/verify_kernel_contracts.py", "--write-generated")
        self.python("scripts/audit/claim_ledger.py", "--write")

    def test_gpu(self):
        # Read the family catalog without loading PyTorch or Triton.
        from scripts.checks.engine import FAMILIES

        family = self.env.get("FAMILY", "")
        if family not in FAMILIES:
            raise ValueError(f"FAMILY must be one of {', '.join(sorted(FAMILIES))}")
        for key in ("CUDA_VISIBLE_DEVICES", "MODEL_PATH", "VOSTI_DEPLOYMENT_BUNDLE"):
            if not self.env.get(key, "").strip() or self.env[key] == "-1":
                raise ValueError(f"{key} is required for test-gpu")
        for key in ("MODEL_PATH", "VOSTI_DEPLOYMENT_BUNDLE"):
            path = Path(self.env[key]).expanduser().resolve()
            if not path.is_dir():
                raise ValueError(f"{key} must name an existing directory: {path}")
            self.env[key] = str(path)
        self.kernel_sources()
        for script in ("kv_store_effect.py", "engine.py", "reference.py"):
            self.python(f"scripts/checks/{script}", family)
        self.python("scripts/checks/causal_confinement.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify", "verify-engine", "verify-kernels",
        "test", "test-gpu", "check", "generate", "architecture", "examples", "diagnostics"))
    parser.add_argument("--suite", choices=("all", "rust", "runtime", "python", "kernels", "checkpoint"),
                        help="Test suite to run with the test command (defaults to all)")
    args = parser.parse_args()
    if args.suite is not None and args.command != "test":
        parser.error("--suite is only valid with test")
    gates = Gates()
    if args.command != "test-gpu":
        gates.env["CUDA_VISIBLE_DEVICES"] = ""
    try:
        if args.command == "test":
            gates.test(args.suite or "all")
        else:
            getattr(gates, args.command.replace("-", "_"))()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{args.command} failed: {error}\n")


if __name__ == "__main__":
    main()
