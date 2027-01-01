"""窗口编码、多任务标签与训练集拟合的标签分档。"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from .audit import split_calendar
from .schema import SplitSpec


@dataclass
class Samples:
    X: np.ndarray
    excess: np.ndarray
    max_dd: np.ndarray
    future_vol: np.ndarray
    dates: np.ndarray
    symbols: np.ndarray
    entry_open: np.ndarray
    forward_excess: np.ndarray
    horizons: tuple[int, ...]
    bucket_edges: dict[int, np.ndarray] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.X)

    def bucketize(self, horizon: int, values: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.bucket_edges[horizon], values).astype(np.int64)

    def direction(self) -> np.ndarray:
        return np.stack(
            [self.bucketize(h, self.excess[:, i]) for i, h in enumerate(self.horizons)], axis=1
        )

    def frame(self, scores: np.ndarray, horizon: int) -> pd.DataFrame:
        return pd.DataFrame({
            "date": self.dates,
            "symbol": self.symbols,
            "score": np.asarray(scores, dtype=np.float64),
            "forward_ret": self.forward_excess[:, self.horizons.index(horizon)],
            "entry_open": self.entry_open,
        })


def fit_bucket_edges(excess: np.ndarray, horizons: tuple[int, ...], n_buckets: int) -> dict[int, np.ndarray]:
    qs = np.linspace(0.0, 1.0, n_buckets + 1)[1:-1]
    return {h: np.quantile(excess[:, i], qs) for i, h in enumerate(horizons)}


def _encode_symbol(group: pd.DataFrame, L: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """向量化编码单只标的全部长度 L 的历史窗口；返回 (windows, ref_close, start_idx)。"""
    adj_factor = group["adj_factor"].to_numpy(dtype=np.float64)
    adj_close = group["close"].to_numpy(dtype=np.float64) * adj_factor
    o = group["open"].to_numpy(dtype=np.float64) * adj_factor
    h = group["high"].to_numpy(dtype=np.float64) * adj_factor
    lo = group["low"].to_numpy(dtype=np.float64) * adj_factor
    v = group["volume"].to_numpy(dtype=np.float64)
    a = group["amount"].to_numpy(dtype=np.float64)

    n = len(group)
    w_o = sliding_window_view(o, L)
    w_h = sliding_window_view(h, L)
    w_l = sliding_window_view(lo, L)
    w_c = sliding_window_view(adj_close, L)
    w_v = sliding_window_view(v, L)
    w_a = sliding_window_view(a, L)
    ref = w_c[:, 0]
    scale = np.where(ref > 0, ref, np.nan)[:, None]
    c = w_c / scale
    o_n = w_o / scale
    h_n = w_h / scale
    l_n = w_l / scale
    X = np.stack(
        [
            np.log(np.clip(o_n, 1e-6, None)),
            np.log(np.clip(h_n, 1e-6, None)),
            np.log(np.clip(l_n, 1e-6, None)),
            np.log(np.clip(c, 1e-6, None)),
            np.log((w_v + 1.0) / (w_v.mean(axis=1, keepdims=True) + 1.0)),
            np.log((w_a + 1.0) / (w_a.mean(axis=1, keepdims=True) + 1.0)),
            h_n - l_n,
            h_n - np.maximum(o_n, c),
            np.minimum(o_n, c) - l_n,
            c - o_n,
        ],
        axis=-1,
    ).astype(np.float32)
    start_idx = np.arange(L - 1, n)
    return X, adj_close, start_idx


def _labels_at(
    adj_close: np.ndarray,
    adj_open: np.ndarray,
    bench: np.ndarray,
    t: np.ndarray,
    horizons: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """按决策时刻 t 计算未来多周期标签（仅用 (t, t+H] 信息）。"""
    n = len(t)
    nh = len(horizons)
    excess = np.full((n, nh), np.nan, dtype=np.float32)
    raw_excess = np.full((n, nh), np.nan, dtype=np.float32)
    max_dd = np.full((n, nh), np.nan, dtype=np.float32)
    fvol = np.full((n, nh), np.nan, dtype=np.float32)
    c_t, b_t = adj_close[t], bench[t]
    log_ret = np.diff(np.log(np.maximum(adj_close, 1e-9)))
    csum = np.r_[0.0, np.cumsum(log_ret)]
    csum2 = np.r_[0.0, np.cumsum(log_ret * log_ret)]
    start = np.maximum(0, t - 20)
    count = np.maximum(t - start, 1)
    mean = (csum[t] - csum[start]) / count
    var = np.maximum((csum2[t] - csum2[start]) / count - mean * mean, 0.0)
    vol_scale = np.maximum(np.sqrt(var), 1e-4)
    for j, h in enumerate(horizons):
        idx = t[:, None] + np.arange(1, h + 1)[None, :]
        fut_c = adj_close[idx]
        fut_b = bench[idx]
        valid = np.isfinite(fut_c).all(axis=1) & np.isfinite(fut_b).all(axis=1) & (fut_c > 0).all(axis=1) & (fut_b > 0).all(axis=1)
        valid &= np.isfinite(c_t) & np.isfinite(b_t) & (c_t > 0) & (b_t > 0)
        raw = np.log(fut_c[:, -1] / c_t) - np.log(fut_b[:, -1] / b_t)
        excess[valid, j] = (raw[valid] / vol_scale[valid]).astype(np.float32)
        # 回测口径：T+1 开盘建仓，持有至 t+1+h 收盘
        entry_o = adj_open[t + 1]
        entry_b = bench[t + 1]
        ok = valid & (entry_o > 0) & (entry_b > 0)
        raw_excess[ok, j] = (np.log(fut_c[ok, -1] / entry_o[ok]) - np.log(fut_b[ok, -1] / entry_b[ok])).astype(np.float32)
        path = np.concatenate([c_t[:, None], fut_c], axis=1)
        running_max = np.maximum.accumulate(path, axis=1)[:, 1:]
        max_dd[valid, j] = np.min(fut_c[valid] / running_max[valid] - 1.0, axis=1).astype(np.float32)
        log_path = np.diff(np.log(np.maximum(path, 1e-9)), axis=1)
        fvol[valid, j] = np.std(log_path[valid], axis=1).astype(np.float32)
    return excess, raw_excess, max_dd, fvol


def build_samples(frame: pd.DataFrame, spec: SplitSpec, split: str) -> Samples:
    """构造一个时间切分的样本集；仅返回特征窗口和 (t, t+H] 标签。"""
    if split not in ("train", "val", "test"):
        raise ValueError(f"未知 split={split}")
    allowed = np.asarray(split_calendar(frame["trade_date"], spec)[split], dtype="datetime64[ns]")
    max_h = max(spec.horizons)
    L = spec.window_len
    Xs, exs, raws, dds, fvs, dates, syms, opens = [], [], [], [], [], [], [], []

    for sym, group in frame.groupby("symbol", sort=False):
        group = group.sort_values("trade_date")
        if len(group) < L + max_h:
            continue
        X, adj_close, t_idx = _encode_symbol(group, L)
        dates_arr = group["trade_date"].to_numpy()[t_idx]
        pos = np.searchsorted(allowed, dates_arr)
        in_range = pos < len(allowed)
        keep = np.zeros(len(dates_arr), dtype=bool)
        keep[in_range] = allowed[pos[in_range]] == dates_arr[in_range]
        keep &= t_idx >= max(L - 1, spec.min_history - 1)
        keep &= t_idx + max_h < len(group)
        if not keep.any():
            continue
        keep &= ~group["is_suspended"].to_numpy(dtype=bool)[t_idx]
        keep &= ~group["limit_up"].to_numpy(dtype=bool)[t_idx]
        keep &= np.isfinite(X).all(axis=(1, 2))
        if not keep.any():
            continue

        t = t_idx[keep]
        bench = group["bench_close"].to_numpy(dtype=np.float64)
        adj_open = group["open"].to_numpy(dtype=np.float64) * group["adj_factor"].to_numpy(dtype=np.float64)
        ex, raw, dd, fv = _labels_at(adj_close, adj_open, bench, t, spec.horizons)
        valid = (
            np.isfinite(ex).all(axis=1) & np.isfinite(raw).all(axis=1)
            & np.isfinite(dd).all(axis=1) & np.isfinite(fv).all(axis=1)
        )
        if not valid.any():
            continue
        Xs.append(X[keep][valid])
        exs.append(ex[valid])
        raws.append(raw[valid])
        dds.append(dd[valid])
        fvs.append(fv[valid])
        dates.append(dates_arr[keep][valid])
        syms.append(np.full(int(valid.sum()), sym, dtype=object))
        entry_open = group["open"].to_numpy(dtype=np.float64) * group["adj_factor"].to_numpy(dtype=np.float64)
        opens.append(entry_open[t + 1][valid])

    if not Xs:
        raise ValueError(f"split={split} 未生成任何样本")
    out = Samples(
        X=np.concatenate(Xs, axis=0),
        excess=np.concatenate(exs, axis=0),
        forward_excess=np.concatenate(raws, axis=0),
        max_dd=np.concatenate(dds, axis=0),
        future_vol=np.concatenate(fvs, axis=0),
        dates=np.concatenate(dates, axis=0),
        symbols=np.concatenate(syms, axis=0),
        entry_open=np.concatenate(opens, axis=0),
        horizons=spec.horizons,
    )
    if split == "train":
        out.bucket_edges = fit_bucket_edges(out.excess, spec.horizons, spec.n_buckets)
    return out


def attach_bucket_edges(target: Samples, train: Samples) -> Samples:
    target.bucket_edges = train.bucket_edges
    return target
