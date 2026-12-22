"""Regression tests for family ownership and shared dispatch."""

import json
import shutil

import pytest

from scripts.audit.check_model_architecture_boundary import (
    ROOT, architecture_boundary_errors, _is_configuration_data_import,
)


@pytest.fixture
def checkout(tmp_path):
    # Exercise the registry on real dispatch modules. An import mutation does
    # not need to rescan every proof and generated certificate in the crate.
    registry = "audit/model_architecture_ownership.json"
    manifest = json.loads((ROOT / registry).read_text())
    for pattern in (registry, "src/*/model_families/mod.rs",
                    "src/boundary/model_families/*/deployment.rs", "src/proof/model/families/mod.rs",
                    "src/boundary/backend_certificates/mod.rs", "src/boundary/backend_certificates/support.rs"):
        for source in ROOT.glob(pattern):
            dest = tmp_path / source.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
    for family, composition in manifest["family_compositions"].items():
        for layer in ("boundary", "exec"):
            append(tmp_path, f"src/{layer}/model_families/{family}/mod.rs", "")
        append(tmp_path, f"src/proof/model/families/{composition}/mod.rs", "")
    for entry in manifest["kernel_qualification"].values():
        append(tmp_path, entry["scope"], "{}")
    for entry in manifest["kernel_interfaces"].values():
        for name in ("manifest", "generator", "generated"):
            append(tmp_path, entry[name], "")
        for consumer in entry["consumer_modules"]:
            append(tmp_path, consumer["path"], "")
    return tmp_path


def append(root, relative, text):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text((path.read_text() if path.exists() else "") + text)


def mutate_json(root, relative, mutate):
    path = root / relative
    data = json.loads(path.read_text())
    mutate(data)
    path.write_text(json.dumps(data))


def test_repository_respects_closed_dispatch_surface():
    assert architecture_boundary_errors() == []


def test_comments_strings_benchmarks_and_helper_names_need_no_exceptions(checkout):
    append(checkout, "src/exec/engine.rs", '\n// Gemma3: ModelArchitecture::Gemma3Text\n'
           '/* use crate::boundary::model_families::gemma3::weights; */\n'
           'const EXAMPLE: &str = "ModelRuntime::Qwen3";\n')
    append(checkout, "scripts/gemma3_experiment.py", '# An intentionally Gemma3-only experiment.\n')
    append(checkout, "src/boundary/model_families/gemma3/shape_helper.rs", '// Private helper.\n')
    append(checkout, "src/proof/model/families/dense_swiglu/geometry.rs", '// Shared helper.\n')
    assert architecture_boundary_errors(checkout) == []


@pytest.mark.parametrize("path,text,error", [
    ("src/exec/engine.rs", "fn example() { ModelArchitecture::FutureFamily; }", "generic Engine"),
    ("src/exec/cache_scheduler/mod.rs", "fn example() { ModelWeightsArchitectureRepr::Qwen3; }", "payload dispatch"),
    ("src/proof.rs", "use crate::boundary::model_families::gemma3::weights;", "family-neutral source imports"),
    ("src/exec/model.rs", "use crate::exec::model_families::gemma3::readiness;", "family-neutral source imports"),
    ("src/boundary/model_families/qwen3/mod.rs", "use crate::boundary::model_families::llama3::weights;", "another family"),
    ("python/vosti_kernels/model_families/qwen3/runtime.py", "from ..llama3 import loader", "another family"),
    ("python/vosti_kernels/model_families/qwen3/runtime.py", "import vosti_kernels.model_families.gemma3.loader", "another family"),
    ("python/vosti_kernels/dense_runtime.py", "from .model_families.gemma4 import loader", "another family"),
    ("src/boundary/tensor_runtime.rs", "pub struct Qwen3LayerWeights {}", "physical weight declaration"),
    ("src/boundary/backend_certificates/support.rs", "#[verifier::external_body] pub proof fn example() {}", "trusted theorem"),
    ("src/boundary/backend_certificates/extra.rs", "pub proof fn example() {}", "inventory is not closed"),
])
def test_forbidden_boundaries_are_rejected(checkout, path, text, error):
    append(checkout, path, "\n" + text + "\n")
    assert any(error in e for e in architecture_boundary_errors(checkout))


def test_family_must_use_common_deployment_assembly(checkout):
    path = checkout / "src/boundary/model_families/gemma3/deployment.rs"
    text = path.read_text().replace("COMMON_DEPLOYMENT::assemble_qualified_model(", "unreviewed_assembly(")
    path.write_text(text)
    assert any("bypasses common assembly" in e for e in architecture_boundary_errors(checkout))


@pytest.mark.parametrize("relative", [
    "src/exec/model_families/gemma3/mod.rs",
    "src/boundary/model_families/qwen3/deployment.rs",
    "python/vosti_kernels/model_families/llama3/scope.json",
])
def test_missing_family_adapter_is_rejected(checkout, relative):
    (checkout / relative).unlink()
    assert architecture_boundary_errors(checkout)


def test_composition_mapping_covers_every_family(checkout):
    mutate_json(checkout, "audit/model_architecture_ownership.json",
                lambda m: m["family_compositions"].pop("gemma3"))
    assert any("map every family" in e for e in architecture_boundary_errors(checkout))


def test_only_runtime_directories_with_scopes_are_families(checkout):
    helper = "python/vosti_kernels/model_families/shared"
    append(checkout, helper + "/helpers.py", "# Shared code.\n")
    assert architecture_boundary_errors(checkout) == []
    append(checkout, helper + "/scope.json", "{}")
    assert any("runtime family scopes differ" in e for e in architecture_boundary_errors(checkout))


def test_configuration_imports_exclude_helpers_and_wildcards():
    prefix = "boundary::model_families::example::config::"
    assert _is_configuration_data_import(prefix + "{ExampleConfig, EXAMPLE_EPSILON}", {"example"})
    for name in ("*", "attention_geometry", "{ExampleConfig, *}", "ExampleConfig as Alias"):
        assert not _is_configuration_data_import(prefix + name, {"example"})
