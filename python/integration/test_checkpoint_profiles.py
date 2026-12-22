"""Check installed checkpoint configs against the same profiles used at sealing."""

import hashlib
import importlib
from pathlib import Path
import unittest

from scripts.common.model_paths import checkpoint_path, supported_families
from vosti_kernels.backend_evidence import canonical_bytes
from vosti_kernels.kernel_selection import select_static_launches


class CheckpointProfileTests(unittest.TestCase):
    def test_local_checkpoints_match_profiles(self):
        root = Path(checkpoint_path("."))
        self.assertTrue(root.is_dir(), f"Set VOSTI_MODEL_ROOT to a checkpoint directory. Missing {root}")
        directories = sorted(path for path in root.iterdir() if path.is_dir())
        checked = []
        for family in supported_families():
            profiles = importlib.import_module(f"vosti_kernels.model_families.{family}.profile")
            adapter = importlib.import_module(f"scripts.deployment.model_families.{family}")
            candidate = adapter.CANDIDATE_ARCHITECTURE
            # The text-only profiles add -text to the checkpoint name.
            by_name = {
                p["model"]["name"].removesuffix("-text").casefold(): p
                for p in profiles.model_profiles()
            }
            for path in directories:
                expected = by_name.get(path.name.casefold())
                if expected is None:
                    continue
                checked.append(path.name)
                with self.subTest(family=family, checkpoint=path.name):
                    config, selected, digest = candidate.checkpoint_profile(path)
                    self.assertEqual(selected, expected)
                    self.assertEqual(canonical_bytes(config), canonical_bytes(profiles.model_config(expected)))
                    self.assertEqual(digest, hashlib.sha256((path / "config.json").read_bytes()).hexdigest())
                    launches = select_static_launches(
                        candidate.scope()["kernel_contracts"], candidate.launch_inventory(selected)
                    )
                    self.assertEqual(canonical_bytes(launches), canonical_bytes(expected["launches"]))
        self.assertTrue(checked, f"No supported checkpoint directories found under {root}")
        print(f"Checked {len(checked)} checkpoint profiles and launch plans ({', '.join(checked)})")


if __name__ == "__main__":
    unittest.main()
