import importlib
import inspect
import unittest

from vosti_kernels.kernel_selection import select_static_launches


FAMILIES = ("qwen3", "gemma3", "gemma4", "llama3")


class KernelSelectionTests(unittest.TestCase):
    def test_every_family_uses_colocated_kernel_selectors(self) -> None:
        dynamic = {"M", "m", "batch_size", "query_length", "cache_length"}
        for family in FAMILIES:
            with self.subTest(family=family):
                profile_module = importlib.import_module(
                    f"vosti_kernels.model_families.{family}.profile"
                )
                scope = profile_module.scope()
                parameters = {}
                for contract in scope["kernel_contracts"]:
                    kernel = importlib.import_module(
                        f"triton_kernels.{contract['module']}"
                    )
                    self.assertTrue(callable(getattr(kernel, "select_config", None)))
                    parameters[contract["wrapper"]] = set(inspect.signature(kernel.select_config).parameters)
                for profile in profile_module.model_profiles():
                    with self.subTest(model=profile["model"]["name"]):
                        inventory = profile_module.launch_inventory(profile)
                        for entry in inventory:
                            params = parameters[entry["wrapper"]]
                            self.assertEqual(set(entry["key"]), params, entry["wrapper"])
                            self.assertTrue(params.isdisjoint(dynamic), entry["wrapper"])
                        selected = select_static_launches(scope["kernel_contracts"], inventory)
                        self.assertEqual(selected, profile["launches"])

    def test_page_size_is_not_configuration(self) -> None:
        forbidden = {"page_size", "page_block_size", "PAGE_BLOCK_SIZE"}
        for family in FAMILIES:
            profile_module = importlib.import_module(
                f"vosti_kernels.model_families.{family}.profile"
            )
            scope = profile_module.scope()
            self.assertTrue(forbidden.isdisjoint(scope["runtime"]))
            for profile in profile_module.model_profiles():
                for launch in profile["launches"]:
                    self.assertTrue(forbidden.isdisjoint(launch["key"]))
                    self.assertTrue(forbidden.isdisjoint(launch["config"]))


if __name__ == "__main__":
    unittest.main()
