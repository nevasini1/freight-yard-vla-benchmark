"""Frozen open-source vision-language encoder + trainable action head.

Tries to load an OpenCLIP image encoder + matching text encoder. Falls back to
a small frozen randomly-initialized image CNN + token-embedding text encoder
when the model isn't installed or fails to download (e.g. offline). The
fallback is still "frozen pretrained features" relative to the action head —
encoder weights are not trained, and the action head must learn from these
fixed features.

In both branches:
    - Encoder weights are frozen (requires_grad=False).
    - Only the projection + action head + state MLP are trained.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cnn_bc import CNNBackbone
from .lang_bc import GRUInstructionEncoder


@dataclass
class FrozenEncoderInfo:
    image_dim: int
    text_dim: int
    image_size: int
    source: str               # "openclip" | "fallback"
    vocab_size: int | None    # None for openclip text branch


class _FallbackImageEncoder(nn.Module):
    """Untrained frozen CNN — random projection, but stable per init seed."""

    def __init__(self, image_size: int = 64, out_dim: int = 128):
        super().__init__()
        self.cnn = CNNBackbone(in_channels=3, out_dim=out_dim, image_size=image_size)
        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.cnn(x)


class _FallbackTextEncoder(nn.Module):
    """Frozen randomly-initialized GRU + embedding."""

    def __init__(self, vocab_size: int, embed_dim: int = 32, hidden_dim: int = 64):
        super().__init__()
        self.gru = GRUInstructionEncoder(vocab_size=vocab_size, embed_dim=embed_dim, hidden_dim=hidden_dim)
        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    @property
    def out_dim(self) -> int:
        return self.gru.out_dim

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.gru(ids, lengths)


def _try_load_openclip(image_size: int):
    """Try to load OpenCLIP. Returns (image_enc_fn, text_enc_fn, image_dim, text_dim, tokenizer) or None."""
    if os.environ.get("FREIGHT_VLA_DISABLE_OPENCLIP", "0") == "1":
        return None
    try:
        import open_clip
    except Exception:
        return None
    try:
        model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
        tokenizer = open_clip.get_tokenizer("ViT-B-32")
    except Exception:
        return None
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    image_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
    image_std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)

    def encode_image(x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        x = (x - image_mean.to(x.device)) / image_std.to(x.device)
        with torch.no_grad():
            return model.encode_image(x).float()

    def encode_text(texts: list[str], device: torch.device) -> torch.Tensor:
        with torch.no_grad():
            tokens = tokenizer(texts).to(device)
            return model.encode_text(tokens).float()

    return encode_image, encode_text, model.visual.output_dim, model.token_embedding.embedding_dim if hasattr(model, "token_embedding") else 512, tokenizer


class FrozenVLMActionHead(nn.Module):
    """Frozen vision+text encoders, small trainable action head."""

    name = "frozen_vlm_action_head"

    def __init__(
        self,
        vocab_size: int,
        state_dim: int = 12,
        horizon: int = 10,
        action_dim: int = 2,
        image_size: int = 64,
    ):
        super().__init__()
        self.horizon = horizon
        self.action_dim = action_dim
        self.image_size = image_size
        self._openclip_text = None  # set if openclip is available

        clip = _try_load_openclip(image_size)
        if clip is not None:
            enc_img, enc_text, img_dim, text_dim, _tok = clip
            self._encode_image_clip = enc_img
            self._encode_text_clip = enc_text
            self.info = FrozenEncoderInfo(image_dim=img_dim, text_dim=text_dim, image_size=224, source="openclip", vocab_size=None)
            self._openclip_text = True
        else:
            self._fb_image = _FallbackImageEncoder(image_size=image_size, out_dim=128)
            self._fb_text = _FallbackTextEncoder(vocab_size=vocab_size)
            self.info = FrozenEncoderInfo(image_dim=128, text_dim=self._fb_text.out_dim, image_size=image_size, source="fallback", vocab_size=vocab_size)

        # Trainable head.
        self.img_proj = nn.Linear(self.info.image_dim, 128)
        self.text_proj = nn.Linear(self.info.text_dim, 64)
        self.state_mlp = nn.Sequential(
            nn.Linear(state_dim, 64), nn.SiLU(),
            nn.Linear(64, 64), nn.SiLU(),
        )
        fused_dim = 128 + 64 + 64
        self.head = nn.Sequential(
            nn.Linear(fused_dim, 256), nn.SiLU(),
            nn.Linear(256, 256), nn.SiLU(),
            nn.Linear(256, horizon * action_dim),
        )

    # ------------------------------------------------------------------

    def encode_image(self, image: torch.Tensor) -> torch.Tensor:
        if self._openclip_text:
            return self._encode_image_clip(image)
        return self._fb_image(image)

    def encode_text(self, text_ids: torch.Tensor, text_len: torch.Tensor, instructions: list[str] | None = None) -> torch.Tensor:
        if self._openclip_text:
            if instructions is None:
                raise RuntimeError("OpenCLIP branch requires raw instruction strings.")
            return self._encode_text_clip(instructions, device=text_ids.device)
        return self._fb_text(text_ids, text_len)

    def forward(self, image: torch.Tensor, state: torch.Tensor, text_ids: torch.Tensor, text_len: torch.Tensor, instructions: list[str] | None = None, **_unused) -> torch.Tensor:
        img_feat = self.encode_image(image)
        text_feat = self.encode_text(text_ids, text_len, instructions=instructions)
        img_e = self.img_proj(img_feat)
        text_e = self.text_proj(text_feat)
        st_e = self.state_mlp(state)
        fused = torch.cat([img_e, st_e, text_e], dim=-1)
        out = self.head(fused)
        return out.view(-1, self.horizon, self.action_dim).tanh()

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def frozen_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if not p.requires_grad)
