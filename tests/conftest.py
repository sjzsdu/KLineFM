"""离线确定性合成面板（不依赖外部行情）。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

torch.backends.mkldnn.enabled = False


def _make_panel(n_symbols: int = 6, n_days: int = 260, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2017-01-02", periods=n_days)
    bench = 3000.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n_days)))
    rows = []
    for i in range(n_symbols):
        sym = f"{600000 + i:06d}.SH"
        end = n_days - 20 if i == n_symbols - 1 else n_days  # 最后一只退市
        adj = np.cumprod(np.r_[1.0, 1.0 + rng.uniform(0.0, 0.002, end - 1)])
        adj_close = 10.0 * (1 + 0.1 * i) * np.exp(np.cumsum(rng.normal(0.0002, 0.015, end) + rng.normal(0.0003, 0.01, end)))
        close = adj_close / adj
        open_ = close * np.exp(rng.normal(0, 0.004, end))
        high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.006, end)))
        low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.006, end)))
        volume = rng.uniform(1e5, 1e7, end)
        amount = volume * close
        prev = np.r_[close[0], close[:-1]]
        rows.append(pd.DataFrame({
            "trade_date": dates[:end],
            "symbol": sym,
            "delisted_date": pd.Timestamp(dates[end - 1]) if i == n_symbols - 1 else pd.NaT,
            "open": open_, "high": high, "low": low, "close": close,
            "volume": volume, "amount": amount,
            "adj_factor": adj,
            "is_suspended": rng.random(end) < 0.005,
            "limit_up": close / prev - 1 >= 0.098,
            "limit_down": close / prev - 1 <= -0.098,
            "industry_code": "",
            "bench_close": bench[:end],
        }))
    panel = pd.concat(rows, ignore_index=True)
    return panel.sort_values(["symbol", "trade_date"], kind="mergesort").reset_index(drop=True)


@pytest.fixture
def panel_factory():
    return _make_panel


@pytest.fixture
def panel() -> pd.DataFrame:
    return _make_panel()
