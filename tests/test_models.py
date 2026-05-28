import os
import torch

from freight_vla.data.dataset import WordVocab
from freight_vla.models.cnn_bc import CNNBC
from freight_vla.models.lang_bc import LangBC

# Disable OpenCLIP for tests so they don't try to download.
os.environ["FREIGHT_VLA_DISABLE_OPENCLIP"] = "1"
from freight_vla.models.frozen_vlm_action_head import FrozenVLMActionHead  # noqa: E402


B, S, H, IMG = 4, 12, 10, 64


def _dummy_text(vocab_size: int = 20):
    ids = torch.randint(2, vocab_size, (B, 24))
    length = torch.full((B,), 8, dtype=torch.long)
    return ids, length


def test_cnn_bc_forward_shape():
    m = CNNBC(state_dim=S, horizon=H, image_size=IMG)
    img = torch.rand(B, 3, IMG, IMG)
    st = torch.rand(B, S)
    out = m(image=img, state=st)
    assert out.shape == (B, H, 2)
    assert out.abs().max().item() <= 1.0 + 1e-6


def test_lang_bc_forward_shape():
    m = LangBC(vocab_size=30, state_dim=S, horizon=H, image_size=IMG)
    img = torch.rand(B, 3, IMG, IMG)
    st = torch.rand(B, S)
    ids, length = _dummy_text(30)
    out = m(image=img, state=st, text_ids=ids, text_len=length)
    assert out.shape == (B, H, 2)


def test_frozen_vlm_action_head_forward_shape_and_freeze():
    m = FrozenVLMActionHead(vocab_size=30, state_dim=S, horizon=H, image_size=IMG)
    img = torch.rand(B, 3, IMG, IMG)
    st = torch.rand(B, S)
    ids, length = _dummy_text(30)
    out = m(image=img, state=st, text_ids=ids, text_len=length, instructions=["x"] * B)
    assert out.shape == (B, H, 2)
    # All trainable params must be in head / projections / state_mlp, not encoders.
    trainable_names = {n for n, p in m.named_parameters() if p.requires_grad}
    for n in trainable_names:
        assert not n.startswith("_fb_image."), n
        assert not n.startswith("_fb_text."), n
    # Action MSE is differentiable through head only.
    loss = out.pow(2).mean()
    loss.backward()
    # At least one head param should have a gradient.
    head_grads = [p.grad is not None and p.grad.abs().sum() > 0 for p in m.head.parameters()]
    assert any(head_grads)
