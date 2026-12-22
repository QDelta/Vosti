"""Checked composition of packed full attention and its shared four-way reduction."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

from scripts.verification.engine_kernel_bindings import FULL_ATTENTION_BINDING
from scripts.verification.kernel_interface_codegen import RenderedKernelInterface, render_kernel_interface
from scripts.verification.paged_attention_adapter_codegen import (
    TEMPLATES, PagedAttentionGeometry, render_paged_templates,
)


@dataclass(frozen=True)
class SplitGqaStage:
    stage: str
    head_dim: int
    pack: int | None
    raw: RenderedKernelInterface
    adapter_body: str

    @property
    def name(self) -> str:
        suffix = f"_p{self.pack}" if self.stage == "split" else ""
        return f"{self.stage}_d{self.head_dim}{suffix}"

    @property
    def body(self) -> str:
        return "verus! {\n" + self.raw.body + "\n}\n" + self.adapter_body

    def manifest(self):
        return {
            "stage": self.stage, "head_dim": self.head_dim, "pack": self.pack,
            "raw": json.loads(self.raw.manifest()),
            "checked_adapter_sha256": hashlib.sha256(self.adapter_body.encode()).hexdigest(),
        }


def _checked_fragment(name, values):
    fragment = (TEMPLATES / "split_gqa" / f"{name}.rs").read_text()
    if "external_body" in fragment or "assume(" in fragment:
        raise ValueError("composition cannot introduce trusted proof bodies")
    return re.sub(r"__([A-Z_]+)__", lambda match: values[match[1]], fragment)


def render_gqa_stage(wrapper, constants, contracts) -> SplitGqaStage:
    """Bind each raw execution once. All packing ratios of width D use merge_dD."""
    common = {"SPLITS", "D_HEAD"}
    if wrapper == "gqa_merge":
        stage, goals = "merge", ("batch_invariance",)
        fields = common | {"BLOCK"}
        layout_ok = constants.get("BLOCK") == 1
    elif wrapper == "gqa_split":
        stage, goals = "split", ("batch_invariance", "selected_row_prefix_equivalence")
        fields = common | {"BLOCK_M", "BLOCK_N", "PACK", "PAGE_BLOCK_SIZE"}
        layout_ok = constants.get("BLOCK_N") == constants.get("PAGE_BLOCK_SIZE") == 64
    else:
        raise ValueError("unknown split GQA stage")
    if (not layout_ok or set(constants) != fields or constants["SPLITS"] != 4
            or any(type(n) is not int or n <= 0 for n in constants.values())):
        raise ValueError(f"unsupported {wrapper} layout")
    kernel = f"{stage}_attention"
    source = Path(__file__).resolve().parents[2] / "kernels/triton_kernels" / f"{wrapper}.py"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    for proof, goal in zip(contracts, goals, strict=True):
        theorem = proof.to_data()["theorem_contract"]
        if (theorem["source_sha256"] != digest or theorem["kernel"] != kernel
                or theorem["goal_name"] != goal or theorem["constants"] != {
                    key: {"kind": "int", "value": value} for key, value in constants.items()
                }):
            raise ValueError(f"expected exact {kernel} {goal} source and specialization")

    interface = render_kernel_interface((contracts,), symbol_prefix=stage)
    raw = interface.representative
    if raw.contracts[0].analyzer_conditions:
        raise ValueError("unexpected conditional batch contract")
    dim = constants["D_HEAD"]
    values = {"D": str(dim)}
    if stage == "merge":
        return SplitGqaStage(stage, dim, None, interface, _checked_fragment("merge", values))

    pack = constants["PACK"]
    selected = raw.contracts[1]
    premises = "\n        && ".join(
        f"{condition.predicate_name}(left, right, packed_selector(free, lane))"
        for condition in selected.analyzer_conditions
    ) or "true"
    geometry = PagedAttentionGeometry("Tq", "H", "Hkv", "NUM_PAGES", "B", "MAX_NUM_PAGES", dim)
    values.update({
        "SIDE": raw.side_type, "EXEC": "gqa_execute", "PACK": str(pack),
        "SELECTED_FREE": selected.free_type,
        "BINDING_REQUIREMENT": f"h == {pack} * hkv,",
        "BINDING_VALIDITY": f"&& geometry.num_attention_heads == {pack} * geometry.num_key_value_heads",
        "SELECTED_CONDITIONS": "forall|lane: int| #![trigger packed_selector(free, lane)] "
                               f"0 <= lane < {pack} ==> (\n        " + premises + ")",
    })
    adapter = render_paged_templates(FULL_ATTENTION_BINDING, geometry, values, layout="split_gqa")
    return SplitGqaStage(stage, dim, pack, interface, adapter + _checked_fragment("composition", values))
