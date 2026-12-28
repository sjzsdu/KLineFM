"""T+1 开盘成交、单边 10bps 成本的分层组合回测。"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def _compound_annual(returns: np.ndarray, periods_per_year: float) -> float:
    r = returns[np.isfinite(returns)]
    if r.size == 0:
        return float("nan")
    equity = float(np.prod(1.0 + r))
    return equity ** (periods_per_year / r.size) - 1.0 if equity > 0 else -1.0


def _max_drawdown(returns: np.ndarray) -> float:
    r = returns[np.isfinite(returns)]
    if r.size == 0:
        return float("nan")
    curve = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(np.r_[1.0, curve])
    return float(np.min(curve / peak[1:] - 1.0))


def quantile_backtest(
    signals: pd.DataFrame, *, cost_bps: float = 10.0, holding_days: int = 5, n_quantiles: int = 5
) -> dict[str, object]:
    """按每 holding_days 个交易日调仓，计算各分层扣费后表现。"""
    cost = cost_bps / 1e4
    periods_per_year = 252.0 / holding_days
    dates = sorted(signals["date"].unique())
    rebalance_dates = dates[::holding_days]
    by_date = dict(tuple(signals.groupby("date", sort=True)))
    q_curves = [[] for _ in range(n_quantiles)]
    ls_curve = []
    turnovers = []
    prev_top: set[str] | None = None
    q_means = []

    for d in rebalance_dates:
        day = by_date[d]
        if len(day) < n_quantiles * 5:
            continue
        ranks = day["score"].rank(method="first", pct=True).to_numpy()
        bins = np.clip(np.floor(ranks * n_quantiles).astype(int), 0, n_quantiles - 1)
        ret = day["forward_ret"].to_numpy(dtype=np.float64)
        syms = day["symbol"].to_numpy()
        means = []
        for q in range(n_quantiles):
            sel = bins == q
            raw = float(np.mean(ret[sel]))
            if q == n_quantiles - 1:
                top = set(syms[sel])
                to = 1.0 if prev_top is None else 1.0 - len(top & prev_top) / max(len(top), 1)
                turnovers.append(to)
                prev_top = top
                raw -= cost * to
            elif q == 0:
                raw -= cost
            q_curves[q].append(raw)
            means.append(raw)
        q_means.append(means)
        ls_curve.append(means[-1] - means[0])

    if not q_means:
        return {"annualized_excess_return": float("nan"), "max_drawdown": float("nan"),
                "turnover": float("nan"), "long_short_annualized_return": float("nan"),
                "quantile_returns": [float("nan")] * n_quantiles,
                "quantile_monotonicity": float("nan"), "quantile_spread": float("nan")}

    top_curve = np.asarray(q_curves[-1], dtype=np.float64)
    mono = float(spearmanr(np.arange(n_quantiles), np.mean(q_means, axis=0)).statistic)
    return {
        "annualized_excess_return": _compound_annual(top_curve, periods_per_year),
        "max_drawdown": _max_drawdown(top_curve),
        "turnover": float(np.mean(turnovers) * periods_per_year) if turnovers else float("nan"),
        "long_short_annualized_return": _compound_annual(np.asarray(ls_curve, dtype=np.float64), periods_per_year),
        "quantile_returns": [float(v) for v in np.mean(q_means, axis=0)],
        "quantile_monotonicity": mono,
        "quantile_spread": float(np.mean(ls_curve)),
    }


def buy_and_hold_backtest(signals: pd.DataFrame, *, cost_bps: float = 10.0) -> dict[str, object]:
    """基准买入持有：仅在首个调仓日支付一次单边成本，之后零换手。"""
    n_days = len(sorted(signals["date"].unique()))
    years = max(n_days / 252.0, 1e-6)
    net = -cost_bps / 1e4
    return {
        "annualized_excess_return": (1.0 + net) ** (1.0 / years) - 1.0,
        "max_drawdown": 0.0,
        "turnover": 1.0 / years,
        "long_short_annualized_return": float("nan"),
        "quantile_returns": [float("nan")],
        "quantile_monotonicity": float("nan"),
        "quantile_spread": float("nan"),
        "supports_signal_metrics": False,
    }
