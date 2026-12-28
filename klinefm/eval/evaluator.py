"""统一评估入口：模型与基线共用同一窗口、标签与回测口径。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from klinefm.data.dataset import Samples

from .backtest import buy_and_hold_backtest, quantile_backtest
from .baselines import ALL_BASELINES, SIGNAL_BASELINES, baseline_scores
from .metrics import signal_metrics


def evaluate_frame(
    dates: np.ndarray, symbols: np.ndarray, scores: np.ndarray, labels: np.ndarray,
    forward_ret: np.ndarray, *, n_quantiles: int = 5, cost_bps: float = 10.0,
    holding_days: int = 5,
) -> dict[str, object]:
    """按完整横截面计算信号指标与扣费回测（支持分块累积后统一评估）。"""
    scores = np.asarray(scores, dtype=np.float64).ravel()
    frame = pd.DataFrame({
        "date": dates, "symbol": symbols, "score": scores, "forward_ret": forward_ret
    })
    metrics = signal_metrics(dates, scores, labels, forward_ret, n_quantiles)
    bt = quantile_backtest(frame, cost_bps=cost_bps, holding_days=holding_days, n_quantiles=n_quantiles)
    metrics.update(bt)
    metrics["supports_signal_metrics"] = True
    return metrics


def evaluate_scores(
    scores: np.ndarray, samples: Samples, *, horizon: int = 5, n_quantiles: int = 5,
    cost_bps: float = 10.0, holding_days: int = 5,
) -> dict[str, object]:
    scores = np.asarray(scores, dtype=np.float64).ravel()
    if len(scores) != len(samples):
        raise ValueError("scores 与样本数不一致")
    h_idx = samples.horizons.index(horizon)
    return evaluate_frame(
        samples.dates, samples.symbols, scores, samples.excess[:, h_idx],
        samples.forward_excess[:, h_idx], n_quantiles=n_quantiles,
        cost_bps=cost_bps, holding_days=holding_days,
    )


def evaluate_all_baselines(
    samples: Samples, *, horizon: int = 5, n_quantiles: int = 5,
    cost_bps: float = 10.0, holding_days: int = 5, names: tuple[str, ...] = ALL_BASELINES,
) -> dict[str, dict[str, object]]:
    out = {}
    for name in names:
        if name == "buy_and_hold":
            out[name] = {
                **buy_and_hold_backtest(samples.frame(np.zeros(len(samples)), horizon), cost_bps=cost_bps),
                "rank_ic_mean": float("nan"), "icir": float("nan"), "ic_positive_ratio": float("nan"),
                "quantile_monotonicity": float("nan"), "quantile_spread": float("nan"),
                "eval_sample_count": 0, "eval_signal_days": 0,
            }
        elif name in SIGNAL_BASELINES:
            out[name] = evaluate_scores(
                baseline_scores(name, samples), samples, horizon=horizon,
                n_quantiles=n_quantiles, cost_bps=cost_bps, holding_days=holding_days,
            )
    return out
