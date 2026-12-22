"""Find local checkpoints and installed model families."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def supported_families() -> tuple[str, ...]:
    """Read family names from their scope files without loading the GPU runtime."""
    return tuple(sorted(path.parent.name for path in
                        (ROOT / "python/vosti_kernels/model_families").glob("*/scope.json")))


def checkpoint_path(name: str) -> str:
    """Resolve a checkpoint under VOSTI_MODEL_ROOT or the local models directory."""
    root = Path(os.environ.get("VOSTI_MODEL_ROOT", str(ROOT / "models")))
    return str(root.expanduser().resolve() / name)
