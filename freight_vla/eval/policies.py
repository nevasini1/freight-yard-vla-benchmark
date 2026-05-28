"""Adapters that wrap policy checkpoints into a uniform act() interface.

Every policy exposes:
    reset(env) -> None
    act(env) -> np.ndarray  # shape (horizon, 2), values in [-1, 1]
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Protocol

import numpy as np
import torch

from ..data.dataset import WordVocab
from ..sim.yard_env import YardVLAEnv, HORIZON, normalize_state
from ..expert.controller import ExpertPolicy
from ..models.cnn_bc import CNNBC
from ..models.lang_bc import LangBC
from ..models.frozen_vlm_action_head import FrozenVLMActionHead


POLICY_TYPES = [
    "expert",
    "cnn_bc_no_language",
    "cnn_bc_with_language",
    "frozen_vlm_action_head",
    "smolvla",                 # optional; raises if lerobot not installed
    "smolvla_with_shield",     # alias used in CLI for shield+VLA
]


class Policy(Protocol):
    name: str
    def reset(self, env: YardVLAEnv) -> None: ...
    def act(self, env: YardVLAEnv) -> np.ndarray: ...


# -----------------------------------------------------------------------------


class ExpertWrapper:
    name = "expert"

    def __init__(self):
        self._expert = ExpertPolicy()

    def reset(self, env: YardVLAEnv) -> None:
        self._expert.reset(env)

    def act(self, env: YardVLAEnv) -> np.ndarray:
        return self._expert.act(env)


class _TorchPolicy:
    """Shared base for torch checkpoint policies."""

    def __init__(self, checkpoint_path: str, device: str, model_cls, expects_text: bool, raw_text: bool = False):
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        self.device = device
        self.expects_text = expects_text
        self.raw_text = raw_text
        self.vocab = WordVocab.from_json(ckpt["vocab"])
        kwargs = dict(state_dim=ckpt["state_dim"], horizon=ckpt["horizon"], image_size=ckpt["image_size"])
        if expects_text:
            kwargs["vocab_size"] = len(self.vocab)
        self.model = model_cls(**kwargs).to(device)
        # FrozenVLMActionHead recreates encoders on init; load only matching keys.
        missing, unexpected = self.model.load_state_dict(ckpt["state_dict"], strict=False)
        if unexpected:
            # Often non-issue (openclip params); fail loudly if many head params missing.
            head_missing = [k for k in missing if k.startswith(("head.", "img_proj", "text_proj", "state_mlp"))]
            if head_missing:
                raise RuntimeError(f"checkpoint missing head params: {head_missing[:6]}")
        self.model.eval()
        self.horizon = ckpt["horizon"]

    def reset(self, env: YardVLAEnv) -> None:
        pass

    def _obs_tensors(self, env: YardVLAEnv) -> dict:
        obs = env._get_obs()
        img = torch.from_numpy(obs["image"]).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(self.device)
        state = torch.from_numpy(normalize_state(obs["state"])).float().unsqueeze(0).to(self.device)
        ids, length = self.vocab.encode(obs["instruction"], max_len=24)
        text_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        text_len = torch.tensor([length], dtype=torch.long, device=self.device)
        out = {"image": img, "state": state, "text_ids": text_ids, "text_len": text_len}
        if self.raw_text:
            out["instructions"] = [obs["instruction"]]
        return out


class CNNBCPolicy(_TorchPolicy):
    name = "cnn_bc_no_language"
    def __init__(self, checkpoint_path: str, device: str):
        super().__init__(checkpoint_path, device, CNNBC, expects_text=False)

    @torch.no_grad()
    def act(self, env: YardVLAEnv) -> np.ndarray:
        t = self._obs_tensors(env)
        out = self.model(image=t["image"], state=t["state"])
        return out.squeeze(0).cpu().numpy().astype(np.float32)


class LangBCPolicy(_TorchPolicy):
    name = "cnn_bc_with_language"
    def __init__(self, checkpoint_path: str, device: str):
        super().__init__(checkpoint_path, device, LangBC, expects_text=True)

    @torch.no_grad()
    def act(self, env: YardVLAEnv) -> np.ndarray:
        t = self._obs_tensors(env)
        out = self.model(image=t["image"], state=t["state"], text_ids=t["text_ids"], text_len=t["text_len"])
        return out.squeeze(0).cpu().numpy().astype(np.float32)


class FrozenVLMHeadPolicy(_TorchPolicy):
    name = "frozen_vlm_action_head"
    def __init__(self, checkpoint_path: str, device: str):
        super().__init__(checkpoint_path, device, FrozenVLMActionHead, expects_text=True, raw_text=True)

    @torch.no_grad()
    def act(self, env: YardVLAEnv) -> np.ndarray:
        t = self._obs_tensors(env)
        out = self.model(
            image=t["image"], state=t["state"],
            text_ids=t["text_ids"], text_len=t["text_len"],
            instructions=t.get("instructions"),
        )
        return out.squeeze(0).cpu().numpy().astype(np.float32)


def load_policy(policy_type: str, checkpoint: str | None, device: str) -> Policy:
    if policy_type == "expert":
        return ExpertWrapper()
    if policy_type == "cnn_bc_no_language":
        assert checkpoint
        return CNNBCPolicy(checkpoint, device)
    if policy_type == "cnn_bc_with_language":
        assert checkpoint
        return LangBCPolicy(checkpoint, device)
    if policy_type == "frozen_vlm_action_head":
        assert checkpoint
        return FrozenVLMHeadPolicy(checkpoint, device)
    if policy_type in ("smolvla", "smolvla_with_shield"):
        from ..models.smolvla_adapter import SmolVLAPolicy  # lazy import
        assert checkpoint
        return SmolVLAPolicy(checkpoint, device)
    raise ValueError(f"Unknown policy_type {policy_type}")
