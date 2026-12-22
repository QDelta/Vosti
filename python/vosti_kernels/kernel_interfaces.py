"""Admission of exact proof cases against the generated kernel interfaces.

This runs when validating a static deployment, never during token serving.
It binds a separately qualified specialization to the interface used by Verus;
proving a new specialization alone does not silently extend that interface.
"""

import hashlib
import json
from pathlib import Path

from .backend_evidence import same_record

RECTANGULAR_KERNEL_INTERFACES = {
    ("matmul.py", "matmul_kernel"): "linear",
    ("qkv_matmul.py", "qkv_matmul_kernel"): "qkv",
    ("rmsnorm.py", "rmsnorm_kernel"): "rms_norm",
    ("rmsnorm_residual.py", "rmsnorm_residual_kernel"): "residual_rms_norm",
    ("gemma_rmsnorm.py", "gemma_rmsnorm_kernel"): "offset_rms_norm",
    ("add.py", "add_kernel"): "add",
    ("silu_mul.py", "silu_mul_kernel"): "silu_mul",
    ("gelu_tanh_mul.py", "gelu_tanh_mul_kernel"): "gelu_tanh_mul",
    ("scale.py", "scale_kernel"): "scale",
    ("softcap.py", "softcap_kernel"): "softcap",
    ("embedding.py", "embedding_kernel"): "embedding",
    ("scaled_embedding.py", "scaled_embedding_kernel"): "scaled_embedding",
    ("qk_norm.py", "head_rms_norm_kernel"): "head_rms_norm",
    ("gemma_qk_norm.py", "gemma_head_rms_norm_kernel"): "offset_head_rms_norm",
    ("rope.py", "rope_kernel"): "rotary",
}


_ATTENTION_STAGES = {
    ("gqa_split.py", "split_attention"): "split",
    ("gqa_merge.py", "merge_attention"): "merge",
    ("fattn_paged_swa.py", "fattn_varlen_paged_swa_kernel"): "swa",
}


def _attention_executions(manifest: dict) -> dict[str, dict]:
    """Bind every execution to exactly one generated branch and inventory entry."""
    stages, sliding = manifest["split_gqa"], manifest["interfaces"]
    if not isinstance(stages, list) or not stages or not isinstance(sliding, list):
        raise ValueError("invalid attention interface lists")
    branches = {}
    for item in stages:
        if (not isinstance(item, dict)
                or set(item) != {"stage", "head_dim", "pack", "raw", "checked_adapter_sha256"}
                or item["stage"] not in ("split", "merge")
                or type(item["head_dim"]) is not int or item["head_dim"] <= 0):
            raise ValueError("invalid split GQA interface")
        stage, dim, pack = item["stage"], item["head_dim"], item["pack"]
        if ((stage == "split" and (type(pack) is not int or pack <= 0))
                or (stage == "merge" and pack is not None) or (stage, dim, pack) in branches):
            raise ValueError("invalid or duplicate split GQA geometry")
        branches[stage, dim, pack] = item["raw"]
    if {d for s, d, _ in branches if s == "split"} != {d for s, d, _ in branches if s == "merge"}:
        raise ValueError("incomplete split GQA stage coverage")
    for item in sliding:
        if (not isinstance(item, dict)
                or set(item) != {"sliding_window", "head_dim", "raw", "checked_adapter_sha256"}
                or item["sliding_window"] is not True
                or type(item["head_dim"]) is not int or item["head_dim"] <= 0
                or ("swa", item["head_dim"], None) in branches):
            raise ValueError("invalid or duplicate sliding-attention geometry")
        branches["swa", item["head_dim"], None] = item["raw"]

    # A valid certificate moved to a different module no longer proves the
    # branch that the model will invoke. Check the index in both directions.
    expected = {}
    for entry in manifest["inventory_contributions"]:
        stage = _ATTENTION_STAGES.get((entry["source"], entry["kernel"]))
        constants = entry["constants"]
        identity = entry["execution_identity"]
        if (stage is None or identity in expected or type(constants.get("D_HEAD")) is not int
                or ("PACK" in constants and type(constants["PACK"]) is not int)):
            raise ValueError("invalid attention inventory contribution")
        expected[identity] = stage, constants["D_HEAD"], constants.get("PACK")
    executions = {}
    for branch, raw in branches.items():
        if not raw["implementations"]:
            raise ValueError("attention interface has no implementation")
        for implementation in raw["implementations"]:
            identity = implementation["execution_identity"]
            if expected.pop(identity, None) != branch:
                raise ValueError("attention execution differs from its unique dispatch branch")
            executions[identity] = implementation
    if expected:
        raise ValueError("attention contribution has no qualified implementation")
    return executions


def load_attention_interfaces() -> dict:
    root = Path(__file__).resolve().parents[2]
    manifest = json.loads((root / "audit/attention_kernel_interfaces.json").read_text())
    if set(manifest) != {"schema_version", "kind", "generated_body_sha256", "interfaces", "split_gqa", "inventory_contributions"}:
        raise ValueError("invalid generated attention interface manifest")
    if manifest["schema_version"] != 3 or manifest["kind"] != "geometry_dispatched_attention_interfaces":
        raise ValueError("unsupported generated attention interface manifest")
    _attention_executions(manifest)
    body = (root / "src/boundary/backend_certificates/attention.rs").read_bytes()
    if hashlib.sha256(body).hexdigest() != manifest["generated_body_sha256"]:
        raise ValueError("generated attention interface source differs from its manifest")
    return manifest


def load_rectangular_interface(name: str) -> dict:
    if name not in RECTANGULAR_KERNEL_INTERFACES.values():
        raise ValueError("unimplemented rectangular interface admission")
    root = Path(__file__).resolve().parents[2]
    manifest = json.loads((root / f"audit/{name}_kernel_interface.json").read_text())
    fields = {
        "rectangular_kernel_interface": {"checked_adapter_sha256", "raw"},
        "geometry_dispatched_rectangular_interfaces": {"checked_dispatch_sha256", "dimensions", "interfaces"},
    }.get(manifest.get("kind"))
    if fields is None or set(manifest) != {"schema_version", "kind", "generated_body_sha256",
            "inventory_contributions"} | fields or manifest["schema_version"] != 1:
        raise ValueError("invalid rectangular interface manifest")
    body = (root / f"src/boundary/backend_certificates/{name}.rs").read_bytes()
    if hashlib.sha256(body).hexdigest() != manifest["generated_body_sha256"]:
        raise ValueError("generated rectangular interface source differs from its manifest")
    return manifest


def rectangular_implementation_records(manifest: dict) -> list[dict]:
    if manifest.get("kind") == "rectangular_kernel_interface":
        return manifest["raw"]["implementations"]
    if manifest.get("kind") == "geometry_dispatched_rectangular_interfaces":
        return [implementation for interface in manifest["interfaces"]
                for implementation in interface["raw"]["implementations"]]
    raise ValueError("unsupported rectangular interface manifest")


def load_mutation_interface() -> dict:
    root = Path(__file__).resolve().parents[2]
    manifest = json.loads((root / "audit/kv_store_kernel_interface.json").read_text())
    if (set(manifest) != {"schema_version", "kind", "generated_body_sha256",
            "inventory_contributions", "checked_dispatch_sha256", "dimensions", "interfaces"}
            or manifest["schema_version"] != 1
            or manifest["kind"] != "geometry_dispatched_mutation_interface"):
        raise ValueError("invalid mutation interface manifest")
    body = (root / "src/boundary/backend_certificates/kv_store.rs").read_bytes()
    if hashlib.sha256(body).hexdigest() != manifest["generated_body_sha256"]:
        raise ValueError("generated mutation interface source differs from its manifest")
    return manifest


def _contribution(case: dict, manifest: dict, kind: str) -> dict:
    """Match the closed source and specialization before inspecting proof roles."""
    contributions = [
        entry for entry in manifest["inventory_contributions"]
        if entry["source"] == case["source"] and entry["kernel"] == case["kernel"]
        and same_record(entry["constants"], case["specialization"])
    ]
    if len(contributions) != 1:
        raise ValueError(f"{kind} specialization is not bound to a unique generated Verus interface")
    return contributions[0]


def _geometry_contracts(contribution: dict, manifest: dict, kind: str) -> list[dict]:
    """Check static shape dispatch for both row kernels and cache writes."""
    identity = contribution["execution_identity"]
    entries = manifest["interfaces"] if "interfaces" in manifest else [manifest]
    matches = [(entry, impl) for entry in entries for impl in entry["raw"]["implementations"]
               if impl["execution_identity"] == identity]
    if len(matches) != 1:
        raise ValueError(f"{kind} specialization has no unique qualified implementation")
    entry, implementation = matches[0]
    if "interfaces" in manifest:
        # Dynamic axes (e.g. the embedding vocabulary) are absent from constants.
        geometry = {name: value for name, value in contribution["constants"].items()
                    if name in manifest["dimensions"]}
        module = "geometry_" + ("_".join(f"{k}_{v}" for k, v in sorted(geometry.items())) or "dynamic")
        if not same_record(entry["geometry"], geometry) or entry["module"] != module:
            raise ValueError(f"{kind} specialization differs from its geometry branch")
    return implementation["standalone_contracts"]


def validate_mutation_interface_case(case: dict, manifest: dict) -> None:
    contribution = _contribution(case, manifest, "mutation")
    goals = _geometry_contracts(contribution, manifest, "mutation")
    if (len(goals) != 1
            or goals[0].get("proof_kind") != "exact_effect"
            or goals[0].get("state_relation") != "before_after"):
        raise ValueError("mutation interface lacks its exact before/after contract")
    if case["structural_contract_digest"] != contribution["structural_contract_digest"]:
        raise ValueError("mutation batch qualification differs from its generated Verus interface")
    semantic = case.get("semantic_proof")
    if (not isinstance(semantic, dict) or semantic.get("kind") != "exact_effect"
            or semantic.get("contract_digest") != goals[0]["raw_contract_digest"]):
        raise ValueError("mutation effect proof differs from its generated Verus interface")


def validate_rectangular_interface_case(case: dict, manifest: dict) -> None:
    contribution = _contribution(case, manifest, "rectangular")
    goals = _geometry_contracts(contribution, manifest, "rectangular")
    if len(goals) != 1 or "proof_kind" in goals[0]:
        raise ValueError("rectangular interface lacks its exact row-projection contract")
    if case["structural_contract_digest"] != goals[0]["raw_contract_digest"]:
        raise ValueError("rectangular proof differs from its generated Verus interface")


def attention_implementation_records(manifest: dict) -> list[dict]:
    """Enumerate the installed implementations in catalog order."""
    return list(_attention_executions(manifest).values())


def validate_attention_interface_case(case: dict, manifest: dict) -> None:
    identity = _contribution(case, manifest, "attention")["execution_identity"]
    contracts = _attention_executions(manifest)[identity]["standalone_contracts"]
    stage = _ATTENTION_STAGES[case["source"], case["kernel"]]
    prefix = "raw" if stage == "swa" else stage
    expected = {prefix + "_batch_invariance": case["structural_contract_digest"]}
    semantic = case.get("semantic_proof")
    if stage == "merge":
        if semantic is not None:
            raise ValueError("merge attention must have only its batch proof")
    else:
        if not isinstance(semantic, dict) or semantic.get("kind") != "conditional_selected_row":
            raise ValueError("attention lacks its selected-row proof")
        expected[prefix + "_selected_row_prefix_equivalence"] = semantic["contract_digest"]
    if (len(contracts) != len(expected) or any("proof_kind" in goal or goal["kernel"] != case["kernel"]
                                              for goal in contracts)
            or {goal["symbol_prefix"]: goal["raw_contract_digest"] for goal in contracts} != expected):
        raise ValueError("attention proof differs from its generated Verus interface")
