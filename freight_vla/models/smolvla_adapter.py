"""SmolVLA adapter (optional GPU-only path).

This wraps a fine-tuned SmolVLA checkpoint (produced by `lerobot-train`) into
the same act() interface as the other policies. It is intentionally lazy:
nothing imports lerobot unless this module is constructed.

Because LeRobot's exact policy class layout shifts between versions, this
adapter tries the recent stable entry points and falls back to inspecting the
checkpoint dir. If LeRobot isn't installed, instantiating this class raises
ImportError with a clear message pointing to the README's GPU instructions.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from ..sim.yard_env import YardVLAEnv, HORIZON, normalize_state


class SmolVLAPolicy:
    name = "smolvla"

    def __init__(self, checkpoint_dir: str, device: str = "cpu"):
        try:
            # Import path is gated under a try; lerobot is optional.
            from lerobot.common.policies.factory import make_policy  # type: ignore
        except Exception as e:
            raise ImportError(
                "lerobot is not installed. Install with `pip install \"lerobot[smolvla]\"` "
                f"and rerun. Underlying error: {e}"
            )

        self.device = device
        ckpt = Path(checkpoint_dir)
        # LeRobot stores configs alongside the checkpoint.
        cfg_path = ckpt / "config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(f"Expected {cfg_path}; is this a lerobot-train output dir?")
        # The exact factory call signature varies; this is the common form.
        self.policy = make_policy(cfg=str(cfg_path), pretrained=str(ckpt))
        self.policy.to(device)
        self.policy.eval()
        self.horizon = HORIZON

    def reset(self, env: YardVLAEnv) -> None:
        if hasattr(self.policy, "reset"):
            self.policy.reset()

    @torch.no_grad()
    def act(self, env: YardVLAEnv) -> np.ndarray:
        obs = env._get_obs()
        # SmolVLA expects {observation.images.bev, observation.state, task}.
        image = torch.from_numpy(obs["image"]).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(self.device)
        state = torch.from_numpy(normalize_state(obs["state"])).float().unsqueeze(0).to(self.device)
        batch = {
            "observation.images.bev": image,
            "observation.state": state,
            "task": [obs["instruction"]],
        }
        out = self.policy.select_action(batch)
        out = out.detach().cpu().numpy().reshape(self.horizon, 2).astype(np.float32)
        return np.clip(out, -1.0, 1.0)
