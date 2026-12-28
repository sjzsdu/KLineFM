"""四个朴素基线：仅使用窗口内历史 K 线信息。"""

from __future__ import annotations

import numpy as np

from klinefm.data.dataset import Samples

LOG_CLOSE_CHANNEL = 3
SIGNAL_BASELINES = ("momentum_20d", "reversal_5d", "moving_average_cross")
ALL_BASELINES = ("buy_and_hold",) + SIGNAL_BASELINES


def baseline_scores(name: str, samples: Samples) -> np.ndarray:
    if name not in SIGNAL_BASELINES:
        raise ValueError(f"未知信号基线: {name}")
    log_c = samples.X[:, :, LOG_CLOSE_CHANNEL].astype(np.float64)
    L = log_c.shape[1]
    if L < 6:
        raise ValueError(f"窗口长度 {L} 不足以计算基线信号")
    if name == "momentum_20d":
        return log_c[:, -1] - log_c[:, -(min(20, L - 1) + 1)]
    if name == "reversal_5d":
        return log_c[:, -6] - log_c[:, -1]
    close_rel = np.exp(log_c[:, -min(20, L):])
    return close_rel[:, -5:].mean(axis=1) / close_rel.mean(axis=1) - 1.0
