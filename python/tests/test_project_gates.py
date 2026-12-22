"""Check that project commands propagate failures and require explicit GPU selection."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from scripts import project


@pytest.fixture
def gates(monkeypatch, tmp_path):
    monkeypatch.setenv("VERUS_CLAIM_TARGET_DIR", str(tmp_path / "build"))
    monkeypatch.delenv("VERUS_CLAIM_VIR_LOG_DIR", raising=False)
    gate = project.Gates()
    gate.require_verus = Mock()
    gate.run = Mock()
    return gate


def test_engine_deletes_stale_vir_before_verifier_and_checks_fresh_output(gates):
    gates.vir_dir.mkdir(parents=True)
    vir = gates.vir_dir / "crate-simple.vir"
    vir.write_text("stale focused result")

    def run(*args, **kwargs):
        if args[0] == gates.cargo_verus:
            assert not vir.exists()
            assert "--fwd-verus-args-to" in args
            vir.write_text("fresh whole-crate result")

    gates.run.side_effect = run
    assert gates.verify_engine() == vir
    calls = gates.run.call_args_list
    assert calls[0].args[:4] == ("cargo", "clean", "-p", "vosti-verus")
    assert calls[-1].args[1:] == (project.ROOT / "scripts/audit/check_verus_trust_manifest.py", vir)


@pytest.mark.parametrize("output", [None, ""])
def test_engine_rejects_missing_or_empty_vir(gates, output):
    def run(*args, **kwargs):
        if args[0] == gates.cargo_verus and output is not None:
            (gates.vir_dir / "crate-simple.vir").write_text(output)

    gates.run.side_effect = run
    with pytest.raises(ValueError, match="fresh, nonempty"):
        gates.verify_engine()
    assert len(gates.run.call_args_list) == 2


def test_failure_stops_aggregate_gate(gates):
    gates.verify = Mock(side_effect=RuntimeError("failed"))
    gates.examples = Mock()
    with pytest.raises(RuntimeError):
        gates.check()
    gates.examples.assert_not_called()


def test_full_check_reuses_engine_proof_for_specification_tests(gates):
    vir = gates.vir_dir / "crate-simple.vir"
    gates.verify_engine = Mock(return_value=vir)
    gates.check()
    commands = [call.args for call in gates.run.call_args_list]
    scripts = [Path(cmd[1]).name for cmd in commands if cmd[0] == project.sys.executable]
    assert "verify_kernel_contracts.py" in scripts
    assert "claim_ledger.py" in scripts
    assert "verify_deployed_kernel_races.py" in scripts
    assert "verify_suffix_independence.py" in scripts
    assert any("--examples" in cmd and cmd[0] == gates.cargo_verus for cmd in commands)
    assert any(cmd[:2] == ("cargo", "test") for cmd in commands)
    assert any("--examples" in cmd and cmd[0] == "cargo" for cmd in commands)
    assert any("python/tests" in cmd and vir in cmd for cmd in commands)
    assert any("pytest" in cmd and "tests" in cmd for cmd in commands)


@pytest.mark.parametrize("suite", ["rust", "runtime", "checkpoint"])
def test_local_suites_run_with_no_verifier_or_gpu(gates, suite):
    gates.require_verus.side_effect = AssertionError("unexpected verifier prerequisite")
    gates.env["CUDA_VISIBLE_DEVICES"] = "3"
    gates.test(suite)
    assert gates.env["CUDA_VISIBLE_DEVICES"] == ""
    assert gates.run.called
    assert all(call.args[0] != gates.cargo_verus for call in gates.run.call_args_list)


def test_generate_always_uses_full_inventory(gates):
    gates.env["FAMILY"] = "gemma4"
    gates.generate()
    assert gates.run.call_args_list[1].args[1:] == (
        project.ROOT / "scripts/verification/verify_kernel_contracts.py", "--write-generated")
    assert gates.run.call_args_list[2].args[1:] == (
        project.ROOT / "scripts/audit/claim_ledger.py", "--write")


def test_missing_verus_is_an_error(monkeypatch):
    monkeypatch.setenv("VERUS", "/nonexistent/verus")
    with pytest.raises(ValueError, match=r"/nonexistent/verus.*Set VERUS"):
        project.Gates().require_verus()


@pytest.mark.parametrize("missing", ["FAMILY", "CUDA_VISIBLE_DEVICES", "MODEL_PATH", "VOSTI_DEPLOYMENT_BUNDLE"])
def test_gpu_missing_inputs_rejected_before_any_subprocess(gates, tmp_path, missing):
    gates.env.update(FAMILY="gemma4", CUDA_VISIBLE_DEVICES="3",
                     MODEL_PATH=str(tmp_path), VOSTI_DEPLOYMENT_BUNDLE=str(tmp_path))
    gates.env.pop(missing)
    with pytest.raises(ValueError, match=missing):
        gates.test_gpu()
    gates.run.assert_not_called()


@pytest.mark.parametrize("family", ["qwen3", "gemma3", "llama3", "gemma4"])
def test_families_use_same_sequential_gpu_gate(gates, tmp_path, family):
    gates.env.update(FAMILY=family, CUDA_VISIBLE_DEVICES="3",
                     MODEL_PATH=str(tmp_path), VOSTI_DEPLOYMENT_BUNDLE=str(tmp_path))
    gates.test_gpu()
    calls = gates.run.call_args_list
    assert [Path(call.args[1]).name for call in calls] == [
        "check_kernel_sources.py", "kv_store_effect.py", "engine.py",
        "reference.py", "causal_confinement.py"]
    assert all(call.args[-1] == family for call in calls[1:4])
