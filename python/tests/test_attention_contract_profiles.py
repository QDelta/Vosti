"""Shared full/SWA inventory and configuration-free semantic regressions."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "kernels")]
from scripts.deployment.common import _selected_proof_cases
from scripts.verification.kernel_interface_registry import load_registry
from scripts.verification.kernel_qualification_inventory import family_cases
from vosti_kernels.model_families.gemma3.profile import model_profiles, scope
from vosti_kernels.model_families.gemma4.profile import model_profiles as gemma4_profiles


def _projection_tile(wrapper, config):
    return wrapper, config["BLOCK_M"], config["BLOCK_N"], config["BLOCK_K"]


class FourNormContractProfileTests(unittest.TestCase):
    def test_attention_semantics_keep_model_parameters_without_query_transform(self):
        layers = (ROOT / "src/boundary/dense_layer_primitives.rs").read_text()
        model = (ROOT / "src/proof/model/four_norm_gated/model.rs").read_text()
        runtime = (ROOT / "src/boundary/tensor_runtime.rs").read_text()
        self.assertNotIn("attention_scaled_query", layers + model)
        self.assertIn("parameters: AttentionParametersRepr", model)
        self.assertIn("dense_swiglu_runtime_attention_matches(runtime, parameters)", runtime)
        self.assertIn("ATTN::checked_runtime_binding", runtime)

    def test_complete_full_swa_profiles_are_collected_by_shared_inventory(self):
        inventories, _ = load_registry()
        for family, profiles in (("gemma3", model_profiles), ("gemma4", gemma4_profiles)):
            cases = family_cases(family, inventories[family])
            models = profiles()
            attention = [(c, constants) for c, constants in cases
                         if c["evidence"] == "conditional_relational_certificate"]
            with self.subTest(family=family):
                # The same projection tile may serve several layers or models.
                # Each distinct tile needs exactly one case per kernel.
                projections = {"linear", "qkv_linear"}
                tiles = {
                    _projection_tile(launch["wrapper"], launch["config"])
                    for profile in models for launch in profile["launches"]
                    if launch["wrapper"] in projections
                }
                self.assertCountEqual(
                    [_projection_tile(c["wrapper"], k)
                     for c, k in cases if c["wrapper"] in projections],
                    tiles,
                )
                self.assertEqual({c["wrapper"] for c, _ in attention},
                                 {"gqa_split", "paged_attention_swa"})
                configs = [p["model"] for p in models]
                split = {(k["PACK"], k["D_HEAD"]) for c, k in cases if c["wrapper"] == "gqa_split"}
                self.assertEqual(split, {
                    (m["num_attention_heads"] // m.get("num_global_key_value_heads", m["num_key_value_heads"]),
                     m.get("global_head_dim", m["head_dim"])) for m in configs
                })
                self.assertEqual({k["D_HEAD"] for c, k in cases if c["wrapper"] == "gqa_merge"},
                                 {dim for _, dim in split})
                self.assertEqual({k["D_HEAD"] for c, k in attention if c["wrapper"] == "paged_attention_swa"},
                                 {m["head_dim"] for m in configs})

    def test_handwritten_semantics_does_not_dispatch_profile_widths(self):
        source = "".join((ROOT / "src/proof/model/four_norm_gated" / name).read_text() for name in
                         ("layers.rs", "model.rs"))
        for width in {p["model"]["hidden_size"] for p in model_profiles()}:
            self.assertNotIn(str(width), source)
        self.assertIn("RT::scaled_embed_kernel_cell_repr", source)
        self.assertIn("RT::offset_rms_norm_kernel_cell_repr", source)
        self.assertNotIn("backend_certificates", source)

    def test_new_row_geometry_is_collected_without_new_binding_tables(self):
        future = deepcopy(model_profiles()[0])
        future["model"]["hidden_size"] = 3072
        scaled = next(x for x in future["launches"] if x["wrapper"] == "gemma3_scaled_embed")
        scaled["key"]["width"] = 3072
        scaled["config"]["D"] = 3072
        cases = _selected_proof_cases(scope(), future["launches"])
        constants = next(c for contract, c in cases if contract["wrapper"] == "gemma3_scaled_embed")
        self.assertEqual(constants["D"], 3072)
        # Collection is not qualification: the shared qualifier must prove
        # this exact case before any deployment can admit it.


if __name__ == "__main__":
    unittest.main()
