"""逐日横截面 RankIC、ICIR 与分层单调性。"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def daily_rank_ic(dates: np.ndarray, scores: np.ndarray, labels: np.ndarray, min_names: int = 3) -> np.ndarray:
    """按交易日计算横截面 Spearman 相关系数；样本不足日记 NaN。"""
    frame = pd.DataFrame({"d": dates, "s": scores, "y": labels})
    values = []
    for _, g in frame.groupby("d", sort=False):
        if len(g) < min_names or g["s"].nunique() < 2 or g["y"].nunique() < 2:
            values.append(np.nan)
        else:
            values.append(spearmanr(g["s"].to_numpy(), g["y"].to_numpy()).statistic)
    return np.asarray(values, dtype=np.float64)


def summarize_ic(daily: np.ndarray) -> dict[str, float]:
    arr = daily[np.isfinite(daily)]
    if arr.size == 0:
        return {"rank_ic_mean": float("nan"), "rank_ic_std": float("nan"), "icir": float("nan"),
                "ic_positive_ratio": float("nan"), "n_days": 0}
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return {
        "rank_ic_mean": float(np.mean(arr)),
        "rank_ic_std": std,
        "icir": float(np.mean(arr) / std) if std > 0 else float("nan"),
        "ic_positive_ratio": float(np.mean(arr > 0)),
        "n_days": int(arr.size),
    }


def quantile_returns(scores: np.ndarray, forward_ret: np.ndarray, n_quantiles: int) -> list[float]:
    """按横截面分位打分，返回各层（低→高）等权未来收益均值。"""
    out = np.full(n_quantiles, np.nan, dtype=np.float64)
    ranks = pd.Series(scores).rank(method="first", pct=True).to_numpy()
    edges = np.floor(ranks * n_quantiles).astype(int)
    edges = np.clip(edges, 0, n_quantiles - 1)
    for q in range(n_quantiles):
        sel = edges == q
        if sel.any():
            out[q] = float(np.mean(forward_ret[sel]))
    return out.tolist()


def monotonicity(means: list[float]) -> float:
    valid = np.asarray([m for m in means if np.isfinite(m)], dtype=np.float64)
    if valid.size < 2:
        return float("nan")
    return float(spearmanr(np.arange(valid.size), valid).statistic)


def signal_metrics(
    dates: np.ndarray, scores: np.ndarray, labels: np.ndarray, forward_ret: np.ndarray, n_quantiles: int
) -> dict[str, object]:
    ic = summarize_ic(daily_rank_ic(dates, scores, labels))
    means = quantile_returns(scores, forward_ret, n_quantiles)
    ic.update({
        "quantile_returns": means,
        "quantile_monotonicity": monotonicity(means),
        "quantile_spread": float(means[-1] - means[0]) if np.isfinite(means[-1]) and np.isfinite(means[0]) else float("nan"),
        "eval_sample_count": int(len(scores)),
        "eval_signal_days": int(pd.Series(dates).nunique()),
    })
    return ic
