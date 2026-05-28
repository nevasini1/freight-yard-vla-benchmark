"""Train a behavior-cloning policy.

Supports the three CPU-friendly model families:
    --model cnn_bc_no_language
    --model cnn_bc_with_language
    --model frozen_vlm_action_head

Usage:
    python -m freight_vla.train.train_bc \
        --dataset data/humble_yard_cpu_v1 \
        --model cnn_bc_with_language \
        --out outputs/cpu_cnn_with_language \
        --device cpu --batch-size 16 --epochs 20 --num-workers 0
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from ..data.dataset import FreightFrameDataset, build_vocab_from_index, load_split_index
from ..models.cnn_bc import CNNBC
from ..models.lang_bc import LangBC
from ..models.frozen_vlm_action_head import FrozenVLMActionHead
from ..utils.seed import seed_everything, resolve_device


MODEL_NAMES = ["cnn_bc_no_language", "cnn_bc_with_language", "frozen_vlm_action_head"]


def _build_model(name: str, vocab_size: int, state_dim: int, horizon: int, image_size: int) -> nn.Module:
    if name == "cnn_bc_no_language":
        return CNNBC(state_dim=state_dim, horizon=horizon, image_size=image_size)
    if name == "cnn_bc_with_language":
        return LangBC(vocab_size=vocab_size, state_dim=state_dim, horizon=horizon, image_size=image_size)
    if name == "frozen_vlm_action_head":
        return FrozenVLMActionHead(vocab_size=vocab_size, state_dim=state_dim, horizon=horizon, image_size=image_size)
    raise ValueError(name)


def _forward(model: nn.Module, batch: dict, device: str, name: str) -> torch.Tensor:
    image = batch["image"].to(device)
    state = batch["state"].to(device)
    text_ids = batch["text_ids"].to(device)
    text_len = batch["text_len"].to(device)
    if name == "cnn_bc_no_language":
        return model(image=image, state=state)
    if name == "cnn_bc_with_language":
        return model(image=image, state=state, text_ids=text_ids, text_len=text_len)
    if name == "frozen_vlm_action_head":
        instructions = batch["instruction"]
        return model(image=image, state=state, text_ids=text_ids, text_len=text_len, instructions=instructions)
    raise ValueError(name)


def _epoch(model: nn.Module, loader: DataLoader, device: str, name: str, opt: torch.optim.Optimizer | None) -> float:
    is_train = opt is not None
    model.train(is_train)
    total = 0.0
    n = 0
    for batch in loader:
        pred = _forward(model, batch, device, name)
        target = batch["action"].to(device)
        loss = (pred - target).pow(2).mean()
        if is_train:
            opt.zero_grad()
            loss.backward()
            opt.step()
        bs = target.shape[0]
        total += loss.item() * bs
        n += bs
    return total / max(n, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--dataset", type=str, required=True)
    p.add_argument("--model", type=str, required=True, choices=MODEL_NAMES)
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-train-steps", type=int, default=0, help="0 = unlimited (full epochs)")
    args = p.parse_args()

    if args.config and Path(args.config).exists():
        with open(args.config) as f:
            cfg = yaml.safe_load(f)
        for k, v in cfg.items():
            if not hasattr(args, k.replace("-", "_")):
                continue
            if getattr(args, k.replace("-", "_")) == p.get_default(k.replace("-", "_")):
                setattr(args, k.replace("-", "_"), v)

    seed_everything(args.seed)
    device = resolve_device(args.device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_dir = Path(args.dataset)
    meta = json.loads((dataset_dir / "meta.json").read_text())
    horizon = int(meta["horizon"])
    image_size = int(meta["image_size"])
    state_dim = int(meta["state_dim"])

    train_idx = load_split_index(dataset_dir, "train")
    vocab = build_vocab_from_index(train_idx)
    (out_dir / "vocab.json").write_text(json.dumps(vocab.to_json(), indent=2))

    train_ds = FreightFrameDataset(dataset_dir, "train", vocab=vocab)
    val_ds = FreightFrameDataset(dataset_dir, "val", vocab=vocab)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = _build_model(args.model, vocab_size=len(vocab), state_dim=state_dim, horizon=horizon, image_size=image_size).to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print(f"[train_bc] model={args.model} device={device} train_params={n_train:,} frozen_params={n_frozen:,}")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=args.weight_decay)

    best_val = float("inf")
    history = []
    for epoch in range(args.epochs):
        t0 = time.time()
        train_loss = _epoch(model, train_loader, device, args.model, opt)
        with torch.no_grad():
            val_loss = _epoch(model, val_loader, device, args.model, None)
        dt = time.time() - t0
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "sec": dt})
        improved = val_loss < best_val
        if improved:
            best_val = val_loss
            ckpt = {
                "state_dict": model.state_dict(),
                "model_name": args.model,
                "vocab": vocab.to_json(),
                "state_dim": state_dim,
                "horizon": horizon,
                "image_size": image_size,
            }
            torch.save(ckpt, out_dir / "best.pt")
        print(f"epoch {epoch:3d} | train_mse={train_loss:.4f} | val_mse={val_loss:.4f} | best={best_val:.4f} | {dt:.1f}s {'*' if improved else ''}")

    (out_dir / "history.json").write_text(json.dumps({
        "model": args.model,
        "device": device,
        "trainable_params": n_train,
        "frozen_params": n_frozen,
        "best_val_mse": best_val,
        "history": history,
        "args": vars(args),
    }, indent=2))


if __name__ == "__main__":
    main()
