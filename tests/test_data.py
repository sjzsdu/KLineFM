"""数据层测试：PIT 审计、窗口编码、标签与 Parquet 回补。"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from conftest import make_panel

from klinefm.data import (
    BARS_COLUMNS,
    N_FEATURES,
    SplitSpec,
    audit_pit,
    build_samples,
    derive_limit_flags,
    ingest_public_seed,
    load_parquet,
    normalize_panel,
    require_audit,
)
from klinefm.data.dataset import attach_bucket_edges

SPEC = SplitSpec(window_len=20, horizons=(1, 5, 20), train_end="2017-08-01",
                 val_end="2017-10-15", test_end="2017-12-01", embargo_days=21, min_history=10)


def test_audit_and_split_embargo(panel):
    assert all(audit_pit(panel, SPEC).values())
    assert require_audit(panel, SPEC) == audit_pit(panel, SPEC)
    bad = panel.copy()
    bad["adj_factor"] = -1.0
    assert not audit_pit(bad, SPEC)["pit_adj_factor_present"]
    bad = pd.concat([panel, panel.iloc[[0]]], ignore_index=True)
    assert not audit_pit(bad, SPEC)["unique_symbol_date"]


def test_windows_and_labels_no_lookahead(panel):
    train = build_samples(panel, SPEC, "train")
    val = attach_bucket_edges(build_samples(panel, SPEC, "val"), train)
    assert train.X.shape[1:] == (20, N_FEATURES)
    assert np.isfinite(train.X).all() and np.isfinite(train.excess).all()
    assert train.excess.shape[1] == 3 and train.forward_excess.shape == train.excess.shape
    assert len(train.bucket_edges) == 3
    assert len(val) > 0 and len(val.bucket_edges) == 3
    # embargo 按交易日计：训练最后决策日 + 最长标签周期 < 验证首日
    cal = pd.DatetimeIndex(sorted(panel["trade_date"].unique()))
    pos = {d: i for i, d in enumerate(cal)}
    assert pos[train.dates.max()] + max(SPEC.horizons) < pos[val.dates.min()]


def test_limit_flags_derived():
    up, down = derive_limit_flags(np.array([11.0, 9.0]), np.array([10.0, 10.0]), "MAIN")
    assert up.tolist() == [True, False] and down.tolist() == [False, True]


def test_normalize_panel_and_parquet_roundtrip(tmp_path):
    panel = make_panel(n_symbols=4, n_days=120)
    seed = tmp_path / "seed"
    (seed / "bars").mkdir(parents=True)
    for sym, g in panel.groupby("symbol"):
        g[["trade_date", "symbol", "open", "high", "low", "close", "volume", "amount"]].to_csv(
            seed / "bars" / f"{sym}.csv", index=False
        )
    panel[["symbol", "trade_date", "adj_factor"]].to_csv(seed / "adj_factor.csv", index=False)
    panel[["trade_date", "bench_close"]].drop_duplicates().to_csv(seed / "bench_close.csv", index=False)
    delist = panel[["symbol", "delisted_date"]].dropna().drop_duplicates()
    delist.to_csv(seed / "delisted.csv", index=False)

    cache = tmp_path / "cache"
    spec = SplitSpec(window_len=20, horizons=(1, 5, 20), train_end="2017-09-01",
                     val_end="2017-10-01", test_end="2017-11-01", embargo_days=21, min_history=10)
    cov = ingest_public_seed(seed, cache, start="2017-01-01", end="2018-06-01", max_symbols=3, seed=42, spec=spec)
    ranked = sorted(panel["symbol"].unique().tolist(),
                    key=lambda sym: hashlib.sha256(f"42:{sym}".encode()).hexdigest())
    chosen = set(ranked[:3])
    assert cov["symbols"] == 3 and cov["rows"] == int(panel["symbol"].isin(chosen).sum())
    loaded = load_parquet(cache)
    assert tuple(loaded.columns) == BARS_COLUMNS
    assert loaded["symbol"].nunique() == 3
    assert normalize_panel(loaded).equals(loaded)
