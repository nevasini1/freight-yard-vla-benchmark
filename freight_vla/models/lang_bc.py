"""CNN + state + language behavior-cloning baseline."""
from __future__ import annotations

import torch
import torch.nn as nn

from .cnn_bc import CNNBackbone


class GRUInstructionEncoder(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 32, hidden_dim: int = 64, pad_id: int = 0):
        super().__init__()
        self.pad_id = pad_id
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        self.out_dim = hidden_dim

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(ids)
        # Pack to ignore padding.
        lengths_cpu = lengths.clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(emb, lengths_cpu, batch_first=True, enforce_sorted=False)
        _out, h = self.gru(packed)
        return h.squeeze(0)


class LangBC(nn.Module):
    """CNN+state+language BC."""

    name = "cnn_bc_with_language"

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

        self.cnn = CNNBackbone(in_channels=3, out_dim=128, image_size=image_size)
        self.text = GRUInstructionEncoder(vocab_size=vocab_size, embed_dim=32, hidden_dim=64)
        self.state_mlp = nn.Sequential(
            nn.Linear(state_dim, 64), nn.SiLU(),
            nn.Linear(64, 64), nn.SiLU(),
        )
        fused_dim = 128 + 64 + self.text.out_dim
        self.head = nn.Sequential(
            nn.Linear(fused_dim, 256), nn.SiLU(),
            nn.Linear(256, 256), nn.SiLU(),
            nn.Linear(256, horizon * action_dim),
        )

    def forward(self, image: torch.Tensor, state: torch.Tensor, text_ids: torch.Tensor, text_len: torch.Tensor, **_unused) -> torch.Tensor:
        img_feat = self.cnn(image)
        text_feat = self.text(text_ids, text_len)
        st_feat = self.state_mlp(state)
        fused = torch.cat([img_feat, st_feat, text_feat], dim=-1)
        out = self.head(fused)
        return out.view(-1, self.horizon, self.action_dim).tanh()
