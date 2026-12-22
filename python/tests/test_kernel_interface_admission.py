"""A fresh proof cannot bypass the Engine's generated interface coverage."""

from copy import deepcopy

import pytest

from vosti_kernels.kernel_interfaces import (
    attention_implementation_records,
    load_attention_interfaces,
    validate_attention_interface_case,
)


def cases():
    manifest = load_attention_interfaces()
    implementations = {item["execution_identity"]: item
                       for item in attention_implementation_records(manifest)}
    result = []
    for contribution in manifest["inventory_contributions"]:
        contracts = {c["symbol_prefix"]: c for c in implementations[contribution["execution_identity"]]["standalone_contracts"]}
        prefix = {"split_attention": "split", "merge_attention": "merge"}.get(contribution["kernel"], "raw")
        result.append(dict(source=contribution["source"], kernel=contribution["kernel"],
            specialization=deepcopy(contribution["constants"]),
            structural_contract_digest=contracts[prefix + "_batch_invariance"]["raw_contract_digest"],
            semantic_proof=None if prefix == "merge" else dict(kind="conditional_selected_row",
                contract_digest=contracts[prefix + "_selected_row_prefix_equivalence"]["raw_contract_digest"])))
    return manifest, result


def test_all_catalog_specializations_are_admitted():
    manifest, inventory = cases()
    assert inventory
    for case in inventory:
        validate_attention_interface_case(case, manifest)


@pytest.mark.parametrize("mutation", ["head_dim", "sliding_window", "duplicate_dimension", "duplicate_execution"])
def test_sliding_receipt_must_match_one_exact_dispatch_branch(mutation):
    manifest, inventory = cases()
    case = next(c for c in inventory if c["source"] == "fattn_paged_swa.py")
    interfaces = manifest["interfaces"]
    first = next(x for x in interfaces if x["head_dim"] == case["specialization"]["D_HEAD"])
    second = next(x for x in interfaces if x["head_dim"] != first["head_dim"])
    if mutation == "head_dim":
        first["head_dim"] = 999
    elif mutation == "sliding_window":
        first["sliding_window"] = False
    elif mutation == "duplicate_dimension":
        second["head_dim"] = first["head_dim"]
    else:
        second["raw"]["implementations"].extend(first["raw"]["implementations"])
    with pytest.raises(ValueError):
        validate_attention_interface_case(case, manifest)


@pytest.mark.parametrize("stage,field", [("split", "pack"), ("merge", "head_dim")])
def test_stage_geometry_requires_integers(stage, field):
    manifest, inventory = cases()
    case = next(c for c in inventory if c["kernel"] == stage + "_attention")
    item = next(x for x in manifest["split_gqa"] if x["stage"] == stage
                and x["head_dim"] == case["specialization"]["D_HEAD"]
                and x["pack"] == case["specialization"].get("PACK"))
    item[field] = float(item[field])
    with pytest.raises(ValueError):
        validate_attention_interface_case(case, manifest)


@pytest.mark.parametrize("mutation", ["geometry", "tile", "batch", "selected", "execution", "duplicate", "omitted_goal"])
def test_unbound_or_mismatched_proof_is_rejected(mutation):
    manifest, inventory = cases()
    index = next(i for i, case in enumerate(inventory) if case["source"] == "fattn_paged_swa.py")
    case = inventory[index]
    contribution = manifest["inventory_contributions"][index]
    if mutation == "geometry":
        case["specialization"]["D_HEAD"] = 64
    elif mutation == "tile":
        case["specialization"]["BLOCK_M"] = 1024
    elif mutation == "batch":
        case["structural_contract_digest"] = "0" * 64
    elif mutation == "selected":
        case["semantic_proof"]["contract_digest"] = "0" * 64
    elif mutation == "execution":
        contribution["execution_identity"] = "0" * 64
    elif mutation == "duplicate":
        manifest["inventory_contributions"].append(deepcopy(contribution))
    else:
        identity = contribution["execution_identity"]
        for interface in manifest["interfaces"]:
            for implementation in interface["raw"]["implementations"]:
                if implementation["execution_identity"] == identity:
                    implementation["standalone_contracts"].pop()
    with pytest.raises(ValueError):
        validate_attention_interface_case(case, manifest)


@pytest.mark.parametrize("mutation", ["stage", "extra", "digest", "swapped_roles"])
def test_split_gqa_requires_both_exact_stage_contracts(mutation):
    manifest, inventory = cases()
    split = next(case for case in inventory if case["kernel"] == "split_attention")
    merge = next(case for case in inventory if case["kernel"] == "merge_attention")
    stages = manifest["split_gqa"]
    case = merge
    if mutation == "stage":
        for stage in stages:
            if stage["stage"] == "merge":
                stage["stage"] = "split"
    elif mutation == "extra":
        merge["semantic_proof"] = split["semantic_proof"]
    elif mutation == "digest":
        merge["structural_contract_digest"] = split["structural_contract_digest"]
    else:
        case = split
        semantic = split["semantic_proof"]
        semantic["contract_digest"], split["structural_contract_digest"] = (
            split["structural_contract_digest"], semantic["contract_digest"])
    with pytest.raises(ValueError):
        validate_attention_interface_case(case, manifest)
