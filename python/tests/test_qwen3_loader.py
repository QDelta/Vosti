import json
from pathlib import Path
import tempfile
import unittest

from vosti_kernels.model_families.qwen3.loader import inspect_text_checkpoint
from vosti_kernels.model_families.qwen3.profile import (
    model_config,
    model_profiles,
)


class Qwen3CheckpointTests(unittest.TestCase):
    def test_canonical_real_fields_for_both_checkpoint_encodings(self) -> None:
        for profile in model_profiles():
            expected = model_config(profile)
            # Both released checkpoints use an integer literal for rope_theta.
            for data in (expected, dict(expected, rope_theta=1_000_000, attention_dropout=0)):
                with self.subTest(model=profile["model"]["name"], theta=data["rope_theta"]):
                    with tempfile.TemporaryDirectory() as tmp:
                        model_path = Path(tmp)
                        (model_path / "config.json").write_text(json.dumps(data))
                        actual = inspect_text_checkpoint(model_path)
                    self.assertEqual(json.dumps(actual, sort_keys=True), json.dumps(expected, sort_keys=True))

    def test_real_field_conversion_does_not_accept_booleans_or_strings(self) -> None:
        config = model_config(model_profiles()[0])
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp)
            for field, value in (("attention_dropout", False), ("rope_theta", "1000000"),
                                 ("tie_word_embeddings", int(config["tie_word_embeddings"]))):
                with self.subTest(field=field):
                    (model_path / "config.json").write_text(json.dumps({**config, field: value}))
                    with self.assertRaises(ValueError):
                        inspect_text_checkpoint(model_path)


if __name__ == "__main__":
    unittest.main()
