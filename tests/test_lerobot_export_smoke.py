"""Smoke test: lerobot_export writes meta + at least one episode artifact."""
import json
import subprocess
import sys
from pathlib import Path


def test_lerobot_export_smoke(tmp_path):
    src = Path("data/smoke")
    if not src.exists():
        # Generate a tiny dataset on the fly.
        subprocess.check_call([
            sys.executable, "-m", "freight_vla.data.generate_dataset",
            "--out", str(src),
            "--train-episodes", "3", "--val-episodes", "1", "--test-episodes", "1",
            "--seed", "0", "--image-size", "64",
        ])
    out = tmp_path / "lerobot_out"
    subprocess.check_call([
        sys.executable, "-m", "freight_vla.data.lerobot_export",
        "--src", str(src), "--out", str(out), "--split", "train",
    ])
    info = json.loads((out / "meta" / "info.json").read_text())
    assert info["total_episodes"] >= 1
    eps = (out / "data" / "chunk-000").glob("episode_*")
    assert any(eps), "expected at least one episode artifact"


def test_smolvla_adapter_optional():
    """SmolVLA adapter raises a clear ImportError when lerobot isn't installed."""
    import importlib.util
    if importlib.util.find_spec("lerobot") is not None:
        return  # lerobot present; nothing to assert
    from freight_vla.models.smolvla_adapter import SmolVLAPolicy
    try:
        SmolVLAPolicy("/nonexistent")
    except ImportError as e:
        assert "lerobot" in str(e).lower()
    else:
        raise AssertionError("Expected ImportError when lerobot not installed")
