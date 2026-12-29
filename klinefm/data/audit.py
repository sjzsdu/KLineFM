"""上线前防穿越自检：任一项失败即阻断训练。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import BARS_COLUMNS, SplitSpec


def split_calendar(dates: pd.Series, spec: SplitSpec) -> dict[str, pd.DatetimeIndex]:
    """按交易日序号切分，并在切分点前预留 embargo 个交易日。"""
    cal = pd.DatetimeIndex(sorted(pd.to_datetime(dates).unique()))
    i1 = int(np.searchsorted(cal, pd.Timestamp(spec.train_end), side="left"))
    i2 = int(np.searchsorted(cal, pd.Timestamp(spec.val_end), side="left"))
    i3 = int(np.searchsorted(cal, pd.Timestamp(spec.test_end), side="left"))
    return {
        "train": cal[: max(0, i1 - spec.embargo_days)],
        "val": cal[i1 : max(i1, i2 - spec.embargo_days)],
        "test": cal[i2:i3],
    }


def audit_pit(frame: pd.DataFrame, spec: SplitSpec) -> dict[str, bool]:
    """检查 schema、PIT 因子、OHLCV 合法性、去重、切分无标签重叠与退市股覆盖。"""
    cols = set(frame.columns)
    schema_ok = set(BARS_COLUMNS).issubset(cols)

    adj = pd.to_numeric(frame["adj_factor"], errors="coerce").to_numpy(dtype=np.float64) if "adj_factor" in cols else np.array([])
    pit_ok = bool(adj.size and np.isfinite(adj).all() and (adj > 0).all())

    bench = pd.to_numeric(frame["bench_close"], errors="coerce").to_numpy(dtype=np.float64) if "bench_close" in cols else np.array([])
    bench_ok = bool(bench.size and np.isfinite(bench).all() and (bench > 0).all())

    flags_ok = all(c in cols and pd.api.types.is_bool_dtype(frame[c]) for c in ("is_suspended", "limit_up", "limit_down"))

    ohlcv_cols = ("open", "high", "low", "close", "volume", "amount")
    ohlcv_ok = set(ohlcv_cols).issubset(cols)
    if ohlcv_ok:
        v = {c: pd.to_numeric(frame[c], errors="coerce").to_numpy(dtype=np.float64) for c in ohlcv_cols}
        ohlcv_ok = bool(
            all(np.isfinite(a).all() for a in v.values())
            and (v["volume"] >= 0).all() and (v["amount"] >= 0).all()
            and (v["high"] >= np.maximum(v["open"], v["close"])).all()
            and (v["low"] <= np.minimum(v["open"], v["close"])).all()
        )

    unique_key = bool({"trade_date", "symbol"}.issubset(cols) and not frame.duplicated(["trade_date", "symbol"]).any())

    delisted = frame["delisted_date"] if "delisted_date" in cols else pd.Series(pd.NaT, index=frame.index)
    last_day = frame.groupby("symbol")["trade_date"].max() if unique_key else pd.Series(dtype="datetime64[ns]")
    includes_delisted = bool(delisted.notna().any() and len(last_day) > 0 and last_day.min() < last_day.max())

    no_overlap = False
    if unique_key:
        cal = pd.DatetimeIndex(sorted(frame["trade_date"].unique()))
        pos = {d: i for i, d in enumerate(cal)}
        parts = split_calendar(frame["trade_date"], spec)
        no_overlap = all(
            pos[parts[a][-1]] + max(spec.horizons) < pos[parts[b][0]]
            for a, b in (("train", "val"), ("val", "test"))
            if parts[a].size and parts[b].size
        )

    no_bars_after_delist = False
    if unique_key and "delisted_date" in cols:
        dd = pd.to_datetime(frame["delisted_date"], errors="coerce")
        no_bars_after_delist = bool((dd.isna() | (frame["trade_date"] <= dd)).all())

    return {
        "schema_complete": schema_ok,
        "pit_adj_factor_present": pit_ok,
        "bench_present": bench_ok,
        "trade_flags_present": flags_ok,
        "ohlcv_valid": ohlcv_ok,
        "unique_symbol_date": unique_key,
        "includes_delisted_symbols": includes_delisted,
        "no_bars_after_delist": no_bars_after_delist,
        "embargo_covers_horizon": spec.embargo_days >= max(spec.horizons),
        "split_no_label_overlap": no_overlap,
    }


def require_audit(frame: pd.DataFrame, spec: SplitSpec) -> dict[str, bool]:
    result = audit_pit(frame, spec)
    failed = [k for k, ok in result.items() if not ok]
    if failed:
        raise ValueError("leakage_audit 失败，阻断训练: " + ", ".join(failed))
    return result
