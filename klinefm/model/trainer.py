"""配置化训练、验证集早停与 checkpoint。"""

from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from klinefm.data.dataset import Samples
from klinefm.eval.metrics import daily_rank_ic, summarize_ic

from .config import Experiment
from .patchtst import PatchTSTTriplet


@dataclass
class FitResult:
    model: PatchTSTTriplet
    best_state: dict[str, torch.Tensor]
    best_epoch: int
    epochs_run: int
    best_val_rankic: float
    history: list[dict[str, float]]


def set_seed(seed: int) -> None:
    """在构造模型与训练前统一重置 RNG，保证同 seed 的产物可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _tensors(samples: Samples) -> tuple[torch.Tensor, ...]:
    return (
        torch.from_numpy(samples.X),
        torch.from_numpy(samples.direction()),
        torch.from_numpy(samples.excess),
        torch.from_numpy(samples.max_dd),
        torch.from_numpy(samples.future_vol),
    )


def predict_excess(model: PatchTSTTriplet, samples: Samples, batch_size: int = 512) -> np.ndarray:
    model.eval()
    x = torch.from_numpy(samples.X)
    parts = []
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            parts.append(model(x[i : i + batch_size])["excess"].numpy())
    return np.concatenate(parts, axis=0)


def _lr_lambda(step: int, warmup: int, total: int) -> float:
    if warmup > 0 and step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(total - warmup, 1)
    return max(0.05, 0.5 * (1.0 + np.cos(np.pi * min(progress, 1.0))))


def _epoch_loss(
    model: PatchTSTTriplet, loader: DataLoader, opt: torch.optim.Optimizer,
    weights: dict[str, float], grad_clip: float, sched: torch.optim.lr_scheduler.LambdaLR,
) -> float:
    model.train()
    total, count = 0.0, 0
    t0 = time.monotonic()
    for step, (x, direction, excess, max_dd, fvol) in enumerate(loader, 1):
        opt.zero_grad(set_to_none=True)
        out = model(x)
        w = weights
        loss_dir = nn.functional.cross_entropy(
            out["direction"].reshape(-1, out["direction"].shape[-1]), direction.reshape(-1)
        )
        loss_ex = nn.functional.huber_loss(out["excess"], excess)
        loss_risk = 0.5 * nn.functional.huber_loss(out["max_dd"], max_dd) + 0.5 * nn.functional.huber_loss(out["future_vol"], fvol)
        loss = w["direction"] * loss_dir + w["excess"] * loss_ex + w["risk"] * loss_risk
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        sched.step()
        total += float(loss.item()) * len(x)
        count += len(x)
        if step % 100 == 0:
            print(f"[epoch] step={step}/{len(loader)} elapsed={time.monotonic() - t0:.1f}s", flush=True)
    return total / max(count, 1)


def fit_model(
    model: PatchTSTTriplet, train: Samples, val: Samples, cfg: Experiment, horizon: int = 5
) -> FitResult:
    set_seed(cfg.seed)
    ds = TensorDataset(*_tensors(train))
    generator = torch.Generator().manual_seed(cfg.seed)
    loader = DataLoader(ds, batch_size=cfg.train.batch_size, shuffle=True, generator=generator, num_workers=0)
    total_steps = len(loader) * cfg.train.epochs
    head_params = list(model.dir_heads.parameters()) + list(model.excess_head.parameters()) + list(model.risk_head.parameters())
    backbone_params = [p for p in model.parameters() if not any(p is hp for hp in head_params)]
    opt = torch.optim.AdamW(
        [{"params": backbone_params, "lr": cfg.train.lr_backbone, "name": "backbone"},
         {"params": head_params, "lr": cfg.train.lr_head, "name": "heads"}],
        weight_decay=cfg.train.weight_decay,
    )
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: _lr_lambda(s, cfg.train.warmup_steps, total_steps)
    )
    h_idx = train.horizons.index(horizon)
    best_state, best_epoch, best_score, bad = None, 0, -float("inf"), 0
    history: list[dict[str, float]] = []
    epochs_run = 0
    for epoch in range(1, cfg.train.epochs + 1):
        epochs_run = epoch
        if cfg.train.head_epochs > 0 and epoch <= cfg.train.head_epochs:
            model.freeze_backbone()
        elif cfg.train.head_epochs > 0 and epoch == cfg.train.head_epochs + 1:
            model.unfreeze_backbone()
        t0 = time.monotonic()
        loss = _epoch_loss(model, loader, opt, cfg.train.loss_weights, cfg.train.grad_clip, sched)
        preds = predict_excess(model, val)[:, h_idx]
        ic = summarize_ic(daily_rank_ic(val.dates, preds, val.excess[:, h_idx]))
        score = ic["rank_ic_mean"] if np.isfinite(ic["rank_ic_mean"]) else -float("inf")
        history.append({"epoch": epoch, "train_loss": loss, "val_rankic_5d": score, "val_icir_5d": ic["icir"]})
        print(
            f"[fit] epoch={epoch}/{cfg.train.epochs} loss={loss:.4f} "
            f"val_rankic_5d={score:.4f} elapsed={time.monotonic() - t0:.1f}s",
            flush=True,
        )
        if score > best_score:
            best_score, best_epoch, best_state = score, epoch, copy.deepcopy(model.state_dict())
            bad = 0
        elif epoch > cfg.train.head_epochs:
            bad += 1
        if epoch > cfg.train.head_epochs and cfg.train.patience > 0 and bad >= cfg.train.patience:
            break
    assert best_state is not None
    model.load_state_dict(best_state)
    return FitResult(model, best_state, best_epoch, epochs_run, best_score, history)
