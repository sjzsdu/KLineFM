"""YAML 实验配置。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DataParams:
    window_len: int = 120
    horizons: tuple[int, ...] = (1, 5, 20)
    n_buckets: int = 3
    train_end: str = "2018-01-01"
    val_end: str = "2019-01-01"
    test_end: str = "2021-01-01"
    embargo_days: int = 21
    min_history: int = 60

    def to_spec(self):
        from klinefm.data.schema import SplitSpec
        return SplitSpec(**asdict(self))


@dataclass(frozen=True)
class ModelParams:
    d_model: int = 192
    nhead: int = 6
    layers: int = 6
    ffn_ratio: int = 4
    dropout: float = 0.1
    pooling: str = "mean"


@dataclass(frozen=True)
class TrainParams:
    epochs: int = 2
    head_epochs: int = 1
    batch_size: int = 256
    lr_head: float = 1e-3
    lr_backbone: float = 3e-5
    weight_decay: float = 0.05
    warmup_steps: int = 1000
    grad_clip: float = 1.0
    patience: int = 4
    loss_weights: dict[str, float] = field(default_factory=lambda: {"direction": 0.4, "excess": 0.4, "risk": 0.2})


@dataclass(frozen=True)
class EvalParams:
    horizon: int = 5
    n_quantiles: int = 5
    cost_bps: float = 10.0
    holding_days: int = 5
    baselines: tuple[str, ...] = ("buy_and_hold", "momentum_20d", "reversal_5d", "moving_average_cross")


@dataclass(frozen=True)
class Experiment:
    seed: int = 42
    data: DataParams = field(default_factory=DataParams)
    model: ModelParams = field(default_factory=ModelParams)
    train: TrainParams = field(default_factory=TrainParams)
    eval: EvalParams = field(default_factory=EvalParams)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "data": {**asdict(self.data), "horizons": list(self.data.horizons)},
            "model": asdict(self.model),
            "train": asdict(self.train),
            "eval": {**asdict(self.eval), "baselines": list(self.eval.baselines)},
        }


def load_config(path: str | Path) -> Experiment:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    d = raw.get("data", {})
    m = raw.get("model", {})
    t = raw.get("train", {})
    e = raw.get("eval", {})
    return Experiment(
        seed=int(raw.get("seed", 42)),
        data=DataParams(
            window_len=int(d.get("window_len", 120)),
            horizons=tuple(int(h) for h in d.get("horizons", (1, 5, 20))),
            n_buckets=int(d.get("n_buckets", 3)),
            train_end=str(d.get("train_end", "2018-01-01")),
            val_end=str(d.get("val_end", "2019-01-01")),
            test_end=str(d.get("test_end", "2021-01-01")),
            embargo_days=int(d.get("embargo_days", 21)),
            min_history=int(d.get("min_history", 60)),
        ),
        model=ModelParams(**m),
        train=TrainParams(**t),
        eval=EvalParams(
            horizon=int(e.get("horizon", 5)),
            n_quantiles=int(e.get("n_quantiles", 5)),
            cost_bps=float(e.get("cost_bps", 10.0)),
            holding_days=int(e.get("holding_days", 5)),
            baselines=tuple(e.get("baselines", ("buy_and_hold", "momentum_20d", "reversal_5d", "moving_average_cross"))),
        ),
    )
